// One pending request and one independent writeback holding register per warp.
module openbpu4_cmd_router import openbpu4_pkg::*; #(
  parameter bit ENABLE_K32 = 1'b0,
  parameter bit ENABLE_DIRECT = 1'b0,
  parameter bit ENABLE_VEC = 1'b0,
  parameter bit ENABLE_FOLD = 1'b0,
  parameter bit ENABLE_IDX = 1'b0,
  parameter bit COMPACT_STATUS = 1'b0,
  parameter bit ATTENTION_ONLY = 1'b0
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

  input logic [9:0] fold_next_i,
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

  output logic vec_cmd_valid,
  output vec_cmd_t vec_cmd,
  input logic vec_cmd_ready, vec_hazard, vec_busy, vec_done,
  input vec_cmd_t vec_active,
  input logic [1:0] vec_slot_live,
  input logic [1:0][2:0] vec_slot_wid,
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

  output logic tma_desc_wr_valid,
  output tma_desc_wr_t tma_desc_wr,
  input logic [7:0] tma_desc_valid_i,
  input tma_desc_t [7:0] tma_desc_i,
  output logic tma_issue_req_valid,
  input logic tma_issue_req_ready,
  output tma_issue_req_t tma_issue_req,
  input logic [15:0][12:0] tma_pending_lines_i,
  input logic tma_drained_i,
  output logic memory_pending_o,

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
  localparam bit HasIndexer = ENABLE_IDX || ENABLE_FOLD;
  localparam logic [3:0] Mma = 4'h0, Commit = 4'h1, WaitMma = 4'h2, Read = 4'h3,
                         Desc = 4'h4, Issue = 4'h5, Ld16 = 4'h6, St16 = 4'h7,
                         Init = 4'h8, ExpectTx = 4'h9, Arrive = 4'ha, Test = 4'hb,
                         PhaseWait = 4'hc, WaitTma = 4'hd, FenceSmem = 4'he, FenceGmem = 4'hf;
  typedef enum logic [2:0] {Idle, MmaDrain, TmaDrain, SmemDrain, GmemDrain, VecDrain} drain_t;
  custom2_req_t [7:0] req_q;
  custom2_sync_rsp_t [7:0] held_q;
  drain_t [7:0] drain_q;
  logic [7:0] pending_q, held_valid_q, candidate, probe_candidates;
  logic [7:0] base_eligible, base_grant;
  logic query_first;
  logic [7:0] is_vec;
  logic vec_sources_ok, vec_eligible;
  // One registered TMEM query. The full request and the response credit
  // stay in the owning warp until the main arbiter actually selects it.
  typedef struct packed {
    logic valid;
    logic [2:0] wid;
    logic vector;
    logic [2:0] op;
    logic [10:0] x, y, z;
    logic mode, slot, static_ok;
  } query_t;
  query_t query_q, query_next;
  logic [7:0] query_owner, query_pick;
  logic query_ready, query_granted, query_rotate;
  custom2_req_t query_req;
  vec_cmd_t query_vec;
  logic [7:0] drain_active, drain_woke, early_ok, dynamic_ok, is_window;
  logic [7:0] grant, desc_candidates, desc_grant, dispatch_ok;
  logic [7:0] mma_candidates, mma_grant, mma_sources_ok, mma_hazard;
  logic [7:0] bar_candidates, bar_grant, fence_smem, fence_gmem;
  localparam logic [7:0] WarpPorts = ATTENTION_ONLY ? 8'h0f : 8'hff;
  logic [7:0] issue_candidates, issue_grant;
  logic [7:0][31:0] issue_bursts;
  custom2_req_t desc_pick, bar_pick, issue_pick;
  logic desc_ok, probe_read_ok;
  logic [7:0][3:0] opcode;
  mma_cmd_t [7:0] decoded;
  logic [1:0][255:0] a_bank;
  logic [7:0][63:0] c_bank;
  logic [3:0][511:0] sb_bank;
  tma_desc_t issue_desc;
  logic [31:0] issue_offset;
  logic [2:0] rr_q, probe_rr_q, probe, winner;
  logic have_probe, blocked, selected, accepted, closing_q, drained;
  logic mma_idle, smem_idle;
  idx_probe_ctx_t probe_ctx_q;
  logic [7:0] memory_pending;
  logic [7:0] owns, visit2, non_native, idx_static_ok;
  logic probe_valid_q, first_visit, final_visit, claim_ok;
  custom2_req_t picked;
  logic [3:0] cmd;

  // The cursor after warp 3 skips the empty upper half in attention mode.
  function automatic logic [2:0] successor(input logic [2:0] owner);
    return ATTENTION_ONLY ? {1'b0, owner[1:0] + 2'd1} : owner + 3'd1;
  endfunction

  // Two fixed-priority scans in parallel. Prefer the suffix at or above
  // the cursor and wrap to the first set bit only when the suffix is empty.
  function automatic logic [7:0] rr_grant(input logic [7:0] mask, input logic [2:0] start);
    logic [7:0] suffix;
    suffix = mask & (8'hff << start);
    return (|suffix) ? (suffix & (~suffix + 8'd1)) : (mask & (~mask + 8'd1));
  endfunction

  function automatic logic [2:0] grant_id(input logic [7:0] g);
    return {|(g & 8'hf0), |(g & 8'hcc), |(g & 8'haa)};
  endfunction

  function automatic custom2_req_t select_req(input logic [7:0] g,
      input custom2_req_t [7:0] requests);
    custom2_req_t [7:0] gated;
    for (int w = 0; w < 8; w++) gated[w] = g[w] ? requests[w] : '0;
    return ((gated[0] | gated[1]) | (gated[2] | gated[3])) |
           ((gated[4] | gated[5]) | (gated[6] | gated[7]));
  endfunction

  function automatic mma_cmd_t decode_mma(input logic [2:0] w, input custom2_req_t r);
    logic [21:0] ext;
    ext = {r.rs1[50:40], r.rs2[50:40]};
    return {w, r.rs2[19:18], r.rs2[17:16], r.rs2[20], r.rs2[21], r.rs1[17:16],
            r.rs1[15:0], r.rs2[15:0], r.rs1[34:24], ext,
            (r.rs2[19:18] == 2'd2 ? 21'd0 : ext[20:0])};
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

  // An active vector protects its future reads until publication. A read
  // of X or Y can share a read-only MMA source but must block a younger D.
  function automatic logic vector_hazard(input mma_cmd_t m, input vec_cmd_t v);
    win_active_t x, y, z;
    x = {1'b1,v.op == 4,v.x[10:9],v.x[8:0],v.x[8:0] | 9'd63};
    y = {v.op != 4 || !v.mode,v.op != 4,v.y[10:9],v.y[8:0],
         v.y[8:0] | (v.op == 3 ? 9'd31 : 9'd63)};
    z = {v.op == 2,1'b1,v.z[10:9],v.z[8:0],v.z[8:0]};
    return window_hazard(m,x) || window_hazard(m,y) || window_hazard(m,z);
  endfunction

  function automatic logic legal_vector(input custom2_req_t r, input vec_cmd_t v);
    logic [16:0] end_addr;
    logic [16:0] span;
    logic [10:0] x, y, z;
    logic xy, xz, yz, common;
    x = v.x;
    y = v.y;
    z = v.z;
    // Aligned 64-column X contains the complete Y slot or none of it.
    xy = x[10:6] == y[10:6];
    xz = x[10:6] == z[10:6];
    yz = y[10:6] == z[10:6];
    span = v.op == 2 ? 17'd512 : (v.op == 3 ? 17'd64 : 17'd32);
    end_addr = {1'b0,v.smem} + span;
    common = (&r.simt_mask) && r.rs1_uniform && r.rs2_uniform &&
             r.rs1[63:33] == 0 && r.rs2[31:21] == 0 && end_addr <= 17'd65536 &&
             x[5:0] == 0;
    case (v.op)
      3'd2: return common && !xy && !xz && !yz && y[5:0] == 0 && z[1:0] == 0 &&
                    v.smem[6:0] == 0 && v.scale_idx < 7 && !v.mode && !v.slot;
      3'd3: return common && !xy && y[4:0] == 0 && z == 0 && v.floor_bits == 0 &&
                    v.scale_idx == 0 && (v.mode ? v.smem == 0 && !v.slot :
                    v.smem[5:0] == 0);
      3'd4: return common && z == 0 && v.floor_bits == 0 && v.scale_idx == 0 &&
                    v.smem[4:0] == 0 && (v.mode ? y == 0 && !v.slot :
                    !xy && y[5:0] == 0);
      default: return 1'b0;
    endcase
  endfunction

  function automatic logic valid_vector_sources(input vec_cmd_t v);
    logic x_ready, y_ready;
    x_ready = &valid_map_i[v.x[10:9]][{v.x[8:6],6'd0}+:64];
    y_ready = &valid_map_i[v.y[10:9]][{v.y[8:6],6'd0}+:64];
    if (v.op == 3 && !v.mode) return x_ready && !vec_slot_live[v.slot];
    if (v.op == 4 && !v.mode) return x_ready && y_ready && vec_slot_live[v.slot] &&
                                     vec_slot_wid[v.slot] == v.wid;
    return x_ready;
  endfunction

  function automatic logic legal_b(input custom2_req_t r, input mma_cmd_t m);
    logic [18:0] step, span, end_addr;
    logic [16:0] contiguous_end;
    logic [6:0] row_bytes;
    logic format_ok;
    contiguous_end = {1'b0, m.b_offset} + (17'd256 << m.n_code);
    if (m.layout == 0)
      return m.b_offset[6:0] == 0 && contiguous_end <= 17'd65536 &&
             (m.fmt == 2'd2 || {r.rs1[50:40],r.rs2[50:40]} == 0);
    // Shift then subtract one step. 31*63*128 + base can exceed 18 bits.
    step = {6'd0,m.pitch,7'd0};
    span = ((m.layout == 5) ? (step << 5) : (step << 4)) - step;
    row_bytes = (m.layout == 1) ? 7'd16 : (m.layout == 4 ? 7'd64 : 7'd32);
    end_addr = {3'd0,m.b_offset} + span + {12'd0,row_bytes};
    case (m.layout)
      3'd1,3'd2: format_ok = m.fmt == 0 && m.n_code == 1;
      3'd3,3'd4: format_ok = m.fmt == 0 && m.n_code == 2;
      3'd5: format_ok = m.fmt == 3 && m.n_code == 2;
      default: format_ok = 1'b0;
    endcase
    return ENABLE_DIRECT && !r.rs1[50] && format_ok && m.pitch != 0 &&
           (m.b_offset[6:0] & (row_bytes - 7'd1)) == 0 && end_addr <= 19'd65536 &&
           (m.layout == 1 ? m.scale_idx < 7 : {m.footer_line,m.scale_idx} == 0);
  endfunction

  function automatic logic legal_mma(input custom2_req_t r, input mma_cmd_t m);
    logic [9:0] d_end, sb_end;
    d_end = {1'b0, m.d_col} + (10'd8 << m.n_code);
    sb_end = {1'b0, m.sb_col} + (10'd1 << m.n_code);
    return {r.rs1[63:51], r.rs1[39:35], r.rs1[23:18], r.rs2[63:51], r.rs2[39:22]} == '0 &&
           m.n_code != 2'd3 && (ENABLE_K32 || m.fmt != 2'd3) && m.d_col[1:0] == '0 && d_end <= 10'd512 &&
           legal_b(r,m) &&
           (m.a_tmem ? (m.a_addr[1:0] == '0 && m.a_addr <= 16'd504) :
                       (m.a_rg == '0 && m.a_addr[6:0] == '0 && m.a_addr <= 16'd65280)) &&
           (m.fmt != 2'd2 || sb_end <= 10'd512) &&
           !source_overlap(m, m.d_rg, m.d_col, d_end);
  endfunction

  // Each maximum-length span touches each bank at most once. A and C
  // share the reduction of each aligned group of four columns. SB can
  // start at any column, so it needs individual bits even at N=32.
  for (genvar blk = 0; blk < 512; blk++) begin : gen_valid_banks
    logic full_block;
    assign full_block = &valid_map_i[blk / 128][4 * (blk % 128) +: 4];
    assign a_bank[blk % 2][blk / 2] = full_block;
    assign c_bank[blk % 8][blk / 8] = full_block;
    for (genvar col = 0; col < 4; col++) begin : gen_sb
      assign sb_bank[col][blk] = valid_map_i[blk / 128][4 * (blk % 128) + col];
    end
  end

  function automatic logic valid_sources(input mma_cmd_t m);
    logic [1:0] a_valid;
    logic [7:0] c_valid;
    logic [3:0] sb_valid;
    // Banks below the starting bank use the following row. The modular
    // distance masks unused banks. Step 1 excludes any out-of-range span.
    a_valid[0] = a_bank[0][{m.a_rg, m.a_addr[8:3] + {5'd0, m.a_addr[2]}}];
    a_valid[1] = a_bank[1][{m.a_rg, m.a_addr[8:3]}];
    for (int b = 0; b < 8; b++) begin
      logic [2:0] delta;
      logic [3:0] row;
      delta = 3'(b) - m.d_col[4:2];
      row = m.d_col[8:5] + 4'(3'(b) < m.d_col[4:2]);
      c_valid[b] = c_bank[b][{m.d_rg, row}] ||
                   (m.n_code == 2'd0 && |delta[2:1]) || (m.n_code == 2'd1 && delta[2]);
    end
    for (int b = 0; b < 4; b++) begin
      logic [1:0] delta;
      logic [6:0] row;
      delta = 2'(b) - m.sb_col[1:0];
      row = m.sb_col[8:2] + 7'(2'(b) < m.sb_col[1:0]);
      sb_valid[b] = sb_bank[b][{m.sb_rg, row}] ||
                    (m.n_code == 2'd0 && |delta) || (m.n_code == 2'd1 && delta[1]);
    end
    return (!m.accum || (&c_valid)) && (!m.a_tmem || (&a_valid)) &&
           (m.fmt != 2'd2 || (valid_map_i[m.sa_rg][m.sa_col] && (&sb_valid)));
  endfunction

  // Every descriptor is eligible, including malformed ones. Only the first
  // descriptor in main RR order could win, so one aperture check suffices.
  function automatic logic legal_desc(input custom2_req_t r, input logic [63:0] aperture);
    logic [64:0] limit;
    limit = {1'b0, r.rs1} + {27'b0, r.rs2[47:16], 6'b0};
    return !r.rs2[5] && r.rs2[63:48] == '0 && r.rs1[5:0] == '0 &&
           r.rs2[15:6] != '0 && r.rs2[15:6] <= 10'd512 &&
           r.rs2[47:16] >= {21'd0, r.rs2[15:6], 1'b0} &&
           r.rs1 >= DdrBase && limit <= {1'b0, DdrBase} + {1'b0, aperture};
  endfunction

  function automatic logic legal_early(input logic [3:0] op, input custom2_req_t r,
      input mma_cmd_t m);
    logic [63:0] a, b;
    logic ok;
    a = r.rs1;
    b = r.rs2;
    case (op)
      Mma: ok = legal_mma(r, m);
      Commit: ok = a[63:4] == '0 && b == '0;
      Read, Ld16, St16: ok = a[63:18] == '0 && a[15:9] == '0 && b == '0 &&
                             (op == Read || a[8:0] <= 9'd496);
      Desc: ok = 1'b1; // The shared check runs in parallel with arbitration.
      Issue: ok = a[63:24] == '0 && a[6:0] == '0 && (a[23] || a[22:19] == '0);
      Init: ok = a[63:4] == '0 && b[63:8] == '0 && b[7:0] != '0;
      ExpectTx, Arrive: ok = a[63:4] == '0 && b[63:24] == '0;
      Test, PhaseWait: ok = a[63:4] == '0 && b[63:1] == '0;
      default: ok = a == '0 && b == '0;
    endcase
    return ok && (&r.simt_mask) && r.rs1_uniform && r.rs2_uniform;
  endfunction

  assign req_ready = WarpPorts & ~pending_q & {8{!closing_q}} &
                     ~(HasIndexer ? (owns | held_valid_q) : 8'd0);
  assign idx_pending_o = HasIndexer && (probe_valid_q || |(pending_q & non_native) ||
                          (ENABLE_FOLD && |(held_valid_q & non_native)));
  assign memory_pending_o = |memory_pending;
  assign candidate = pending_q & ~held_valid_q;
  for (genvar w = 0; w < 8; w++) begin : gen_decode
    // Include held offers and requests that lost arbitration. A TMA or
    // fence must not enter the shared memory path after the AMO flush.
    assign memory_pending[w] =
      (WarpPorts[w] && req_valid[w] && {req[w].funct7_lo,req[w].funct3} inside {5'h05,5'h0f}) ||
      (pending_q[w] && !non_native[w] && opcode[w] inside {Issue,FenceGmem});
    assign owns[w] = WarpPorts[w] && probe_valid_q && probe_ctx_q.wid == 3'(w);
    assign visit2[w] = owns[w] && idx_probe_done && !held_valid_q[w];
    assign is_vec[w] = ENABLE_VEC && req_q[w].funct7_lo == 3 &&
                       req_q[w].funct3 inside {3'd2,3'd3,3'd4};
    assign non_native[w] = req_q[w].funct7_lo[1] && !is_vec[w];
    assign idx_static_ok[w] = req_q[w].funct7_lo == 2'd3 && (&req_q[w].simt_mask) &&
                              req_q[w].rs1_uniform && req_q[w].rs2_uniform &&
                              req_q[w].rs1 == SmemBase + 64'hff80 &&
                              ((ENABLE_IDX && req_q[w].funct3 == 0 && req_q[w].rs2[63:6] == 0) ||
                               (ENABLE_FOLD && req_q[w].funct3 == 1 && !fold_next_i[9] &&
                                req_q[w].rs2 == {55'd0,fold_next_i[8:0]}));
    assign opcode[w] = {req_q[w].funct7_lo[0], req_q[w].funct3};
    assign decoded[w] = decode_mma(3'(w), req_q[w]);
    assign early_ok[w] = !non_native[w] && !is_vec[w] && legal_early(opcode[w], req_q[w], decoded[w]);
    assign fence_smem[w] = candidate[w] && early_ok[w] && opcode[w] == FenceSmem;
    assign fence_gmem[w] = candidate[w] && early_ok[w] && opcode[w] == FenceGmem;
    assign bar_candidates[w] = candidate[w] && early_ok[w] &&
                               opcode[w] >= Init && opcode[w] <= PhaseWait;
    assign desc_candidates[w] = candidate[w] && !non_native[w] && opcode[w] == Desc;
    assign issue_candidates[w] = candidate[w] && !non_native[w] && opcode[w] == Issue;
    assign mma_hazard[w] = window_hazard(decoded[w], win_active_i) ||
                           (vec_busy && vector_hazard(decoded[w],vec_active));
    assign mma_sources_ok[w] = valid_sources(decoded[w]);
    assign mma_candidates[w] = candidate[w] && early_ok[w] && opcode[w] == Mma && !mma_hazard[w];
    assign dispatch_ok[w] = candidate[w] && early_ok[w] && dynamic_ok[w] &&
                            (opcode[w] != Desc || desc_ok) && (opcode[w] != Read || probe_read_ok);
    assign is_window[w] = !non_native[w] &&
                          (opcode[w] == Read || opcode[w] == Ld16 || opcode[w] == St16);
  end

  assign desc_grant = rr_grant(desc_candidates, rr_q);
  assign desc_pick = select_req(desc_grant, req_q);
  assign desc_ok = legal_desc(desc_pick, ddr_bytes_i);

  // Prepare the next probe in parallel with the current hazard check.
  // Excluding the resident owner unconditionally keeps grant and overlap
  // off the selector, and prevents a just-consumed request from reappearing.
  assign probe_candidates = candidate & ((early_ok & is_window) | is_vec);
  assign probe = query_q.wid;
  assign query_owner = query_q.valid ? (8'd1 << probe) : 8'd0;
  assign query_pick = rr_grant(probe_candidates & ~query_owner,
                               query_q.valid ? successor(probe) : probe_rr_q);
  assign query_req = select_req(query_pick, req_q);
  assign query_vec = {grant_id(query_pick),query_req.rd,query_req.funct3,
                      query_req.rs1[10:0],query_req.rs1[21:11],query_req.rs1[32:22],
                      query_req.rs2[15:0],query_req.rs2[18:16],query_req.rs2[19],
                      query_req.rs2[20],query_req.rs2[63:32]};
  assign query_next = {|query_pick, query_vec.wid, query_req.funct7_lo[1], query_vec.op,
                       query_req.funct7_lo[1] ? query_vec.x :
                         {query_req.rs1[17:16],query_req.rs1[8:0]},
                       query_vec.y, query_vec.z, query_vec.mode, query_vec.slot,
                       legal_vector(query_req, query_vec)};

  // Only immutable fields cross this boundary. The hazard tracker, source
  // map, retained slots and target capacity are sampled at the actual grant.
  assign have_probe = query_q.valid && win_cmd_ready;
  assign win_qry_rg = query_q.x[10:9];
  assign win_qry_col = query_q.x[8:0];
  assign win_qry_is_ld16 = query_q.op != Read[2:0];
  assign probe_read_ok = valid_map_i[win_qry_rg][win_qry_col];
  assign vec_cmd = {probe,req_q[probe].rd,query_q.op,query_q.x,query_q.y,query_q.z,
                    req_q[probe].rs2[15:0],req_q[probe].rs2[18:16],
                    query_q.mode,query_q.slot,req_q[probe].rs2[63:32]};
  assign blocked = query_q.vector ? vec_hazard :
                   (query_q.op == St16[2:0] ? mma_live_wr_overlap : mma_live_rd_overlap);
  assign vec_sources_ok = valid_vector_sources(vec_cmd);
  assign vec_eligible = query_q.valid && query_q.vector &&
                        (!query_q.static_ok || (win_cmd_ready && !blocked && !vec_busy && vec_cmd_ready));
  assign query_ready = query_q.vector ? vec_eligible : (have_probe && !blocked);
  assign vec_cmd_valid = rst_n && query_granted && query_q.vector &&
                         query_q.static_ok && vec_sources_ok;

  // Keep an eligible loser. A blocked owner yields to the next candidate
  // without leaving a hole. Even while the port is busy a malformed vector
  // must be able to reach the arbiter for rejection.
  assign query_rotate = !query_ready && (|query_pick) &&
                        (win_cmd_ready || |(probe_candidates & is_vec));
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear_o) query_q <= '0;
    else if (!query_q.valid || query_granted || query_rotate) query_q <= query_next;
  end

  always_comb begin
    for (int w = 0; w < 8; w++) begin
      logic [63:0] a;
      logic [40:0] offset;
      logic [3:0] slot;
      logic [13:0] lines;
      logic signed [25:0] balance;
      logic hazard, capacity;
      tma_desc_t desc;
      a = req_q[w].rs1;
      slot = a[22:19];
      desc = tma_desc_i[a[18:16]];
      // A 32-bit burst count cannot contain a nonzero byte offset above
      // bit 37. Reject high coordinate bits before the narrow shift.
      offset = {3'd0, req_q[w].rs2[37:0]} << desc.elem_log2;
      issue_bursts[w] = offset[37:6];
      lines = {1'b0, tma_pending_lines_i[slot]} + {4'd0, desc.tile_lines};
      balance = $signed({bar_tx_bytes_i[slot][24], bar_tx_bytes_i[slot]}) -
                $signed({5'd0, lines, 7'd0});
      hazard = 1'b0;
      capacity = 1'b1;
      dynamic_ok[w] = 1'b1;
      if (!non_native[w]) case (opcode[w])
        Mma: begin
          capacity = mma_cmd_ready;
          hazard = mma_hazard[w];
          dynamic_ok[w] = mma_sources_ok[w];
        end
        Commit: begin
          capacity = commit_req_ready;
          dynamic_ok[w] = bar_can_arrive_i[a[3:0]];
        end
        // Legal windows compete only through the registered probe.
        // Malformed scalar windows still reject in the base arbiter.
        Read, Ld16, St16: hazard = 1'b1;
        Issue: begin
          capacity = tma_issue_req_ready;
          dynamic_ok[w] = tma_desc_valid_i[a[18:16]] && req_q[w].rs2[63:38] == '0 &&
                          offset[40:38] == '0 && offset[5:0] == '0 &&
                          {1'b0, offset[37:6]} + {22'd0, desc.tile_lines, 1'b0} <=
                          {1'b0, desc.total_bursts} &&
                          {2'd0, a[15:7]} + {1'b0, desc.tile_lines} <= 11'd512 &&
                          (!a[23] || (bar_valid_i[slot] && !(ENABLE_IDX && idx_locked_i[slot]) &&
                                      balance >= -26'sd16777216));
        end
        FenceGmem: capacity = !lsu_gmem_store_inflight_i && l1d_fence_req_ready;
        default: ;
      endcase
      base_eligible[w] = !is_vec[w] && (visit2[w] || (candidate[w] && (non_native[w] ?
                         (ENABLE_FOLD || !idx_static_ok[w] || (!probe_valid_q && !idx_busy_i)) :
                         (!early_ok[w] || (!hazard && (!dynamic_ok[w] || capacity))))));
    end
  end

  // The only late contender is a single registered Window/Vector owner.
  // Compute both possible outcomes before the live Tensor query returns.
  // Removing a losing owner cannot change the order of any other class.
  assign base_grant = rr_grant(base_eligible, rr_q);
  assign query_first = |(rr_grant(base_eligible | query_owner, rr_q) & query_owner);
  assign query_granted = query_ready && query_first;
  assign selected = (|base_eligible) || query_ready;
  assign grant = query_granted ? query_owner : base_grant;
  assign winner = query_granted ? probe : grant_id(base_grant);
  assign picked = select_req(grant, req_q);
  // A first visit consumes the request without answering it. The second
  // competes in the same arbitration using only the retained context.
  // Only the legacy command waits for capacity in arbitration. A valid
  // folded command that lost the probe reservation returns BUSY immediately.
  logic busy_response;
  assign busy_response = ENABLE_FOLD && |(grant & candidate & idx_static_ok) &&
                         (probe_valid_q || idx_busy_i);
  assign first_visit = |(grant & candidate & idx_static_ok) && !busy_response;
  assign final_visit = |(grant & visit2);
  assign claim_ok = idx_probe_ok && (ENABLE_FOLD || (idx_claimable_i[probe_ctx_q.slot] &&
                    bar_parity_i[probe_ctx_q.slot] == probe_ctx_q.parity));
  assign idx_probe_req = rst_n && first_visit;
  assign idx_start_valid = rst_n && final_visit && claim_ok;
  assign idx_probe_abort = rst_n && final_visit && !claim_ok;
  assign idx_step1_reject_o = HasIndexer && rst_n && selected && candidate[winner] &&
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

  assign cmd = {picked.funct7_lo[0], picked.funct3};
  assign accepted = |(grant & dispatch_ok);
  // Whenever the queue is ready, all hazard-free legal MMAs compete,
  // even those that will reject. Form their first payload independently
  // of TMA, source validity and the main grant. Only the main grant fires.
  assign mma_grant = rr_grant(mma_candidates, rr_q);
  assign mma_cmd = decode_mma(grant_id(mma_grant), select_req(mma_grant, req_q));
  assign mma_cmd_valid = |(grant & mma_candidates & mma_sources_ok);
  assign mma_valid_set_en = mma_cmd_valid && mma_cmd_ready;
  assign mma_valid_d_rg = mma_cmd.d_rg;
  assign mma_valid_d_col = mma_cmd.d_col;
  assign mma_valid_n_code = mma_cmd.n_code;
  assign commit_req_valid = accepted && cmd == Commit;
  assign commit_req = {winner, picked.rs1[3:0]};
  assign win_cmd_valid = |(grant & dispatch_ok & is_window);
  assign win_cmd = {probe, req_q[probe].rd, query_q.op == Read[2:0] ? 2'd2 :
                    (query_q.op == St16[2:0] ? 2'd1 : 2'd0), win_qry_rg, win_qry_col};
  assign tma_desc_wr_valid = accepted && cmd == Desc;
  assign tma_desc_wr = {desc_pick.rs2[2:0], desc_pick.rs2[4:3], desc_pick.rs2[15:6],
                        desc_pick.rs2[47:16], desc_pick.rs1};

  // When the FIFO is ready every Issue competes, even a rejection. A
  // successful grant must therefore be the first Issue in main RR order.
  // Under backpressure a later reject can win but never writes the FIFO.
  // Reuse the checked burst offset. Only aligned offsets below 2^38 bytes
  // can pass, so the low six base bits need no adder.
  assign issue_grant = rr_grant(issue_candidates, rr_q);
  assign issue_pick = select_req(issue_grant, req_q);
  assign issue_desc = tma_desc_i[issue_pick.rs1[18:16]];
  always_comb begin
    issue_offset = '0;
    for (int w = 0; w < 8; w++)
      issue_offset |= issue_bursts[w] & {32{issue_grant[w]}};
  end
  assign tma_issue_req_valid = !query_granted && |(base_grant & issue_candidates & dispatch_ok);
  assign tma_issue_req = {issue_desc.global_base + {26'd0, issue_offset, 6'd0},
                          issue_pick.rs1[15:7], issue_desc.tile_lines,
                          issue_pick.rs1[23], issue_pick.rs1[22:19]};
  // Every statically legal barrier competes without a capacity or hazard
  // test. A window probe can delay the first barrier in RR order, but it
  // cannot select a different one. Present its payload ahead of the main
  // grant so the barrier can check the old slot and compute credit early.
  assign bar_grant = rr_grant(bar_candidates, rr_q);
  assign bar_pick = select_req(bar_grant, req_q);
  assign bar_router_req = {bar_pick.funct3, grant_id(bar_grant),
                           bar_pick.rs1[3:0], bar_pick.rs2[23:0]};
  assign bar_router_req_valid = !query_granted && |(base_grant & bar_candidates);
  // Store drain and cache capacity already qualify the grant. A fence
  // needs no other command's dynamic checks or selected payload bits.
  assign smem_fence_fire_o = |(grant & fence_smem);
  assign l1d_fence_req_valid = |(grant & fence_gmem);

  assign mma_idle = !mma_any_live_i && !commit_any_live_i;
  assign smem_idle = smem_lsu_wr_drained_i && !lsu_smem_store_inflight_i;

`ifndef SYNTHESIS
  // Reference the original grant-dependent response on each real hit.
  custom2_sync_rsp_t decision;
  drain_t park_kind;
  logic decision_park;
  logic [31:0] decision_status;
  always_comb begin
    park_kind = Idle;
    if (vec_cmd_valid) park_kind = VecDrain;
    else if (accepted) begin
      case (cmd)
        WaitMma: if (!mma_idle) park_kind = MmaDrain;
        WaitTma: if (!tma_drained_i) park_kind = TmaDrain;
        FenceSmem: if (!smem_idle) park_kind = SmemDrain;
        FenceGmem: park_kind = GmemDrain;
        default: ;
      endcase
    end
  end
  assign decision_park = bar_router_req_valid ? bar_router_rsp.park_warp : (park_kind != Idle);
  assign decision_status = busy_response ? 32'd1 : bar_router_req_valid ? bar_router_rsp.status :
                                                  ((accepted || vec_cmd_valid) ? 32'd0 : 32'hffff_ffff);
  assign decision = final_visit ?
                    {probe_ctx_q.wid, probe_ctx_q.rd, 2'b00, claim_ok ? 32'd0 : 32'hffff_ffff} :
                    {winner, picked.rd, win_cmd_valid, decision_park, decision_status};
`endif

  always_comb begin
    for (int w = 0; w < 8; w++) begin
      drain_active[w] = drain_q[w] != Idle;
      case (drain_q[w])
        VecDrain: drain_woke[w] = vec_done && vec_active.wid == 3'(w);
        MmaDrain: drain_woke[w] = mma_idle;
        TmaDrain: drain_woke[w] = tma_drained_i;
        SmemDrain: drain_woke[w] = smem_idle;
        GmemDrain: drain_woke[w] = l1d_fence_done_i;
        default: drain_woke[w] = 1'b0;
      endcase
    end
  end
  assign warp_waiting_o = bar_warp_waiting_i | drain_active;
  assign warp_woke_o = bar_warp_woke_i | drain_woke;
  assign drained = pending_q == '0 && held_valid_q == '0 && drain_active == '0 &&
                   mma_idle && tma_drained_i && win_drained_i && !vec_busy && vec_slot_live == 0 && bar_drained_i &&
                   smem_drained_i && tmem_drained_i &&
                   dot_empty_i && (!HasIndexer || (!probe_valid_q && !idx_busy_i && idx_drained_i));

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
      if (query_q.valid && (query_granted || query_rotate)) probe_rr_q <= successor(probe);
      else if (query_ready) probe_rr_q <= probe;
      if (selected) rr_q <= successor(winner);
    end
  end

  for (genvar w = 0; w < 8; w++) begin : gen_warp_q
    localparam bit ActivePort = WarpPorts[w];
    logic warp_hit, consume;
    drain_t local_drain;
    custom2_sync_rsp_t reply;

    // A response port has a fixed warp owner. Prepare its payload before
    // the live Tensor query returns. The shared barrier and source probes
    // describe the winner only. A loser never captures their speculative
    // values. An Indexer second visit uses its retained context.
    always_comb begin
      local_drain = Idle;
      reply = {3'(w), req_q[w].rd, 2'b00, 32'hffff_ffff};
      if (owns[w]) begin
        reply.rd = probe_ctx_q.rd;
        reply.status = claim_ok ? 32'd0 : 32'hffff_ffff;
      end else if (bar_candidates[w]) begin
        reply.park_warp = bar_router_rsp.park_warp;
        // The integrated Barrier returns only 0, 1 and all ones. Consume
        // two bits here so the aliased error bit does not drive 31
        // independent status selects at every fixed warp port.
        reply.status = COMPACT_STATUS ?
                       {{31{bar_router_rsp.status[1]}}, bar_router_rsp.status[0]} :
                       bar_router_rsp.status;
      end else if (is_vec[w] && query_q.static_ok && vec_sources_ok) begin
        local_drain = VecDrain;
        reply.park_warp = 1'b1;
        reply.status = 32'd0;
      end else if (dispatch_ok[w]) begin
        case (opcode[w])
          WaitMma: if (!mma_idle) local_drain = MmaDrain;
          WaitTma: if (!tma_drained_i) local_drain = TmaDrain;
          FenceSmem: if (!smem_idle) local_drain = SmemDrain;
          FenceGmem: local_drain = GmemDrain;
          default: ;
        endcase
        reply.is_async_win = is_window[w];
        reply.park_warp = local_drain != Idle;
        reply.status = 32'd0;
      end else if (ENABLE_FOLD && idx_static_ok[w] && (probe_valid_q || idx_busy_i)) begin
        reply.status = 32'd1;
      end
    end

    assign consume = grant[w] && candidate[w];
    assign warp_hit = (consume && !first_visit) || (final_visit && owns[w]);
    assign rsp_valid[w] = ActivePort && rst_n && (held_valid_q[w] || warp_hit);
    assign rsp[w] = held_valid_q[w] ? held_q[w] : reply;
`ifndef SYNTHESIS
    always_ff @(posedge clk) if (rst_n && warp_hit) begin
      assert (!held_valid_q[w] && rsp[w] == decision);
      assert (local_drain == park_kind);
    end
`endif
    always_ff @(posedge clk) begin
      if (!rst_n || !ActivePort) begin
        pending_q[w] <= 1'b0;
        req_q[w] <= '0;
        held_q[w] <= '0;
        held_valid_q[w] <= 1'b0;
        drain_q[w] <= Idle;
      end else begin
        if (req_ready[w] && req_valid[w]) req_q[w] <= req[w];
        if (consume) pending_q[w] <= 1'b0;
        else if (req_ready[w] && req_valid[w]) pending_q[w] <= 1'b1;

        // The integrated attention SIMT accepts every response, even
        // during pause. Only the generic interface needs a second copy.
        if (ATTENTION_ONLY) begin
          held_q[w] <= '0;
          held_valid_q[w] <= 1'b0;
        end else if (warp_hit && !rsp_ready[w]) begin
          held_q[w] <= reply;
          held_valid_q[w] <= 1'b1;
        end else if (held_valid_q[w] && rsp_ready[w]) begin
          held_valid_q[w] <= 1'b0;
        end

        if (warp_hit && local_drain != Idle) drain_q[w] <= local_drain;
        else if (drain_woke[w]) drain_q[w] <= Idle;
      end
    end
  end

`ifndef SYNTHESIS
  // Compare with direct round-robin arbitration and the original wide
  // grant-dependent payload. Ignore untransferred data on invalid cycles.
  logic [7:0] eligible;
  tma_desc_t picked_desc;
  assign eligible = base_eligible | (query_ready ? query_owner : 8'd0);
  assign picked_desc = tma_desc_i[picked.rs1[18:16]];
  always_ff @(posedge clk) if (rst_n) begin
    if (ATTENTION_ONLY) begin
      assert (req_valid[7:4] == '0 && rsp_ready == '1);
      assert (pending_q[7:4] == '0 && held_valid_q == '0 && drain_active[7:4] == '0);
      assert (!rr_q[2] && !probe_rr_q[2] && !(query_q.valid && probe[2]));
      assert (!(probe_valid_q && probe_ctx_q.wid[2]) && grant[7:4] == '0);
    end
    assert (l1d_fence_req_valid == (accepted && cmd == FenceGmem));
    assert (smem_fence_fire_o == (accepted && cmd == FenceSmem));
    if (l1d_fence_req_valid) assert (!lsu_gmem_store_inflight_i && l1d_fence_req_ready);
    assert ((base_eligible & probe_candidates) == '0);
    assert (grant == rr_grant(eligible, rr_q));
    assert (winner == grant_id(grant));
    assert (tma_issue_req_valid == (accepted && cmd == Issue));
    if (tma_issue_req_valid) begin
      assert (grant == issue_grant && tma_issue_req_ready);
      assert (tma_issue_req == {picked_desc.global_base + (picked.rs2 << picked_desc.elem_log2),
                                picked.rs1[15:7], picked_desc.tile_lines,
                                picked.rs1[23], picked.rs1[22:19]});
    end
    if (query_q.valid) begin
      assert (probe_candidates[probe] && query_q.vector == is_vec[probe]);
      assert (query_q.op == req_q[probe].funct3);
      if (query_q.vector) begin
        assert ({query_q.z,query_q.y,query_q.x} == req_q[probe].rs1[32:0]);
        assert ({query_q.slot,query_q.mode} == req_q[probe].rs2[20:19]);
        assert (query_q.static_ok == legal_vector(req_q[probe], vec_cmd));
      end else begin
        assert (query_q.x == {req_q[probe].rs1[17:16],req_q[probe].rs1[8:0]});
      end
    end
    if (query_granted) assert (query_ready);
    if (win_cmd_valid) begin
      assert (query_granted && !query_q.vector && win_cmd_ready && !blocked);
      assert (win_cmd == {winner, picked.rd, cmd == Read ? 2'd2 : (cmd == St16 ? 2'd1 : 2'd0),
                          picked.rs1[17:16], picked.rs1[8:0]});
    end
    assert (!(|(bar_candidates & ~eligible)));
    assert (bar_router_req_valid == (accepted && cmd >= Init && cmd <= PhaseWait));
    if (bar_router_req_valid) begin
      if (COMPACT_STATUS)
        assert (bar_router_rsp.status inside {32'd0, 32'd1, 32'hffff_ffff});
      assert (bar_grant == grant);
      assert (bar_router_req == {picked.funct3, winner, picked.rs1[3:0], picked.rs2[23:0]});
    end
  end
  assert property (@(posedge clk) disable iff (!rst_n)
                   vec_cmd_valid |-> !accepted && !idx_probe_req && !idx_start_valid &&
                   !win_cmd_valid && !mma_cmd_valid && decision_park);
  assert property (@(posedge clk) disable iff (!rst_n)
                   query_ready && !query_granted |=> $stable(query_q));
  assert property (@(posedge clk) disable iff (!rst_n)
                   query_granted |=> !(|(query_owner & $past(query_owner))));
  initial assert ($bits(req_q[0]) == 148 && $bits(decision) == 42 && $bits(probe_ctx_q) == 14);
  assert property (@(posedge clk) disable iff (!rst_n)
                   $onehot0({idx_probe_req, idx_start_valid, idx_probe_abort}));
  assert property (@(posedge clk) disable iff (!rst_n) idx_probe_req |->
                   !probe_valid_q && !idx_busy_i && !rsp_valid[winner]);
  assert property (@(posedge clk) disable iff (!rst_n) idx_start_valid || idx_probe_abort |->
                   probe_valid_q && idx_probe_done && rsp_valid[probe_ctx_q.wid]);
  assert property (@(posedge clk) disable iff (!rst_n) selected |-> !held_valid_q[winner]);
  assert property (@(posedge clk) disable iff (!rst_n)
                   $onehot0(grant) && ((|grant) == selected) && (grant & ~eligible) == '0);
  assert property (@(posedge clk) disable iff (!rst_n)
                   |(grant & desc_candidates) |-> grant == desc_grant);
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear_o |->
                   drained && !probe_valid_q && !idx_start_valid);
  if (!HasIndexer) begin : gen_disabled
    assert property (@(posedge clk) disable iff (!rst_n)
                     req_ready == (WarpPorts & ~pending_q & {8{!closing_q}}) &&
                     !(idx_probe_req || idx_start_valid || idx_probe_abort || idx_step1_reject_o));
  end
  assert property (@(posedge clk) disable iff (!rst_n) mma_cmd_valid |->
                   mma_cmd_ready && !window_hazard(mma_cmd, win_active_i) &&
                   grant == mma_grant && mma_cmd == decode_mma(winner, picked));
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
                     $signed({6'd0, tma_pending_lines_i[s], 7'd0}) >= -26'sd16777216);
  end
`endif
endmodule
