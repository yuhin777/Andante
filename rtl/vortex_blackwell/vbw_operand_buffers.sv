// Rolling A ping-pong buffer (2 x 256 B + 2 x 16 B scales), B tile buffer
// (16 x 128 B + 16 x 8 B scales), 4-entry C read assembly FIFO, deadline-
// ordered SMEM refill arbiter with 1-edge return-to-dot forwarding, and
// 16-bank TMEM read request generator with simultaneous 2-group C + TMEM A
// and scale prefetch.
//
// Critical invariant: zero combinational path from dot_issue_fire_o to either
// SMEM or TMEM read arbiters. Slot releases are registered on the last
// consuming dot issue edge e, making replacement grants earliest on edge e+1.

`default_nettype none

module vbw_operand_buffers
  import vbw_pkg::*;
#(
  parameter int TC_RD_TAG_W = $bits(vbw_tc_rd_tag_t)
) (
  input  logic                                    clk,
  input  logic                                    rst_n,

  // Command queue state
  input  vbw_cmd_rec_t [NUM_RECORDS-1:0]          rec_i,
  input  logic                                    head_i,
  input  logic [1:0]                              count_i,
  input  logic                                    exec_valid_i,
  input  logic                                    exec_rec_i,
  input  logic [5:0]                              exec_slice_i,
  input  logic                                    rec_accept_valid_i,
  input  logic                                    rec_accept_id_i,
  input  logic                                    rec_accept_malformed_i,

  // Dependency tracker queries
  output logic                                    q_c_rec_o,
  output logic [5:0]                              q_c_slice_o,
  input  logic                                    q_c_dep_ok_i,

  output logic [A_SLOTS-1:0]                      q_a_rec_o,
  output logic [A_SLOTS-1:0][1:0]                 q_a_rg_o,
  input  logic [A_SLOTS-1:0]                      q_a_h0_dep_ok_i,
  input  logic [A_SLOTS-1:0]                      q_a_h1_dep_ok_i,

  output logic [A_SLOTS-1:0]                      q_sa_rec_o,
  input  logic [A_SLOTS-1:0]                      q_sa_dep_ok_i,

  input  logic [NUM_RECORDS-1:0][1:0]             sb_half_dep_ok_i,

  input  logic                                    exec_c_dep_ok_i,
  input  logic                                    exec_a_h0_dep_ok_i,
  input  logic                                    exec_a_h1_dep_ok_i,
  input  logic                                    exec_sa_dep_ok_i,
  input  logic                                    exec_sb_dep_ok_i,

  // SMEM 128 B/cycle read port
  output logic                                    smem_req_valid,
  input  logic                                    smem_req_ready,
  output logic [8:0]                              smem_req_line,
  output vbw_smem_tag_t                           smem_req_tag,
  input  logic                                    smem_rsp_valid,
  output logic                                    smem_rsp_ready,
  input  logic [1023:0]                           smem_rsp_data,
  input  vbw_smem_tag_t                           smem_rsp_tag,

  // TMEM per-bank read channel (to vbw_tmem_partition)
  output logic [TMEM_BANKS-1:0]                   tc_rd_req_valid,
  input  logic [TMEM_BANKS-1:0]                   tc_rd_req_ready,
  output logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0]  tc_rd_req_addr,
  output logic [TMEM_BANKS-1:0][TC_RD_TAG_W-1:0]  tc_rd_req_tag,
  input  logic [TMEM_BANKS-1:0]                   tc_rd_rsp_valid,
  output logic [TMEM_BANKS-1:0]                   tc_rd_rsp_ready,
  input  logic [TMEM_BANKS-1:0][TMEM_WORD_W-1:0]  tc_rd_rsp_data,
  input  logic [TMEM_BANKS-1:0][TC_RD_TAG_W-1:0]  tc_rd_rsp_tag,

  // Dot issue & D writeback credit interface
  input  logic                                    d_credit_avail_i,
  output logic                                    operands_ready_o,
  output logic                                    dot_issue_fire_o,
  output logic                                    dot_is_fp4_o,
  output logic                                    dot_acc_en_o,
  output vbw_slice_tag_t                          dot_tag_o,
  output logic [DOT_ROWS-1:0][255:0]              dot_a_o,
  output logic [DOT_COLS-1:0][255:0]              dot_b_o,
  output logic [DOT_ROWS-1:0][15:0]               dot_sa_o,
  output logic [DOT_COLS-1:0][15:0]               dot_sb_o,
  output logic [DOT_ROWS-1:0][DOT_COLS-1:0][31:0] dot_c_o,

  // Stall classification and per-client TMEM read grant telemetry
  output logic                                    stall_no_d_credit_o,
  output logic                                    stall_cross_cmd_dep_o,
  output logic                                    stall_missing_operand_o,
  output logic [TMEM_BANKS-1:0]                   tc_c_rd_grant_o,
  output logic [TMEM_BANKS-1:0]                   tc_a_rd_grant_o,
  output logic [TMEM_BANKS-1:0]                   tc_sa_rd_grant_o,
  output logic [TMEM_BANKS-1:0]                   tc_sb_rd_grant_o
);
  // ---------------------------------------------------------------------------
  // Payload storage (unreset; control valid/rcvd bits govern all reads)
  // ---------------------------------------------------------------------------
  logic [A_SLOTS-1:0][DOT_ROWS-1:0][255:0]        a_data_q;
  logic [A_SLOTS-1:0][DOT_ROWS-1:0][15:0]         a_scale_q;
  logic [B_SLOTS-1:0][DOT_COLS-1:0][255:0]        b_data_q;
  logic [B_SLOTS-1:0][DOT_COLS-1:0][15:0]         b_scale_q;
  logic [C_FIFO_DEPTH-1:0][DOT_ROWS-1:0][127:0]   c_data_q;

  // ---------------------------------------------------------------------------
  // Registered slot ownership, tracking, and per-record progress cursors
  // ---------------------------------------------------------------------------
  logic [A_SLOTS-1:0]                             a_alloc_q;
  logic [A_SLOTS-1:0]                             a_rec_q;
  logic [A_SLOTS-1:0][1:0]                        a_rg_q;
  logic [A_SLOTS-1:0][1:0]                        a_smem_sent_q;
  logic [A_SLOTS-1:0][1:0]                        a_smem_rcvd_q;
  logic [A_SLOTS-1:0][1:0][DOT_ROWS-1:0]          a_tmem_sent_q;
  logic [A_SLOTS-1:0][1:0][DOT_ROWS-1:0]          a_tmem_rcvd_q;
  logic [A_SLOTS-1:0][DOT_ROWS-1:0]               a_sa_sent_q;
  logic [A_SLOTS-1:0][DOT_ROWS-1:0]               a_sa_rcvd_q;
  logic [NUM_RECORDS-1:0][2:0]                    a_next_rg_q;

  logic [B_SLOTS-1:0]                             b_alloc_q;
  logic [B_SLOTS-1:0]                             b_rec_q;
  logic [B_SLOTS-1:0]                             b_smem_sent_q;
  logic [B_SLOTS-1:0]                             b_smem_rcvd_q;
  logic [B_SLOTS-1:0][DOT_COLS-1:0]               b_sb_sent_q;
  logic [B_SLOTS-1:0][DOT_COLS-1:0]               b_sb_rcvd_q;
  logic [NUM_RECORDS-1:0][B_SLOTS-1:0]            b_claimed_q;

  logic [C_FIFO_DEPTH-1:0]                        c_rec_q;
  logic [C_FIFO_DEPTH-1:0][5:0]                   c_slice_q;
  logic [C_FIFO_DEPTH-1:0][8:0]                   c_dcol_q;
  logic [C_FIFO_DEPTH-1:0][DOT_ROWS-1:0]          c_sent_q;
  logic [C_FIFO_DEPTH-1:0][DOT_ROWS-1:0]          c_rcvd_q;
  logic [1:0]                                     c_head_q;
  logic [1:0]                                     c_tail_q;
  logic [2:0]                                     c_cnt_q;
  logic [NUM_RECORDS-1:0][6:0]                    c_next_slice_q;

  // Constant response readiness (every issued SMEM and TMEM read has a slot)
  assign smem_rsp_ready  = 1'b1;
  assign tc_rd_rsp_ready = {TMEM_BANKS{1'b1}};

  // Active command identities
  logic older_id;
  logic younger_id;
  logic older_legal;
  logic younger_legal;

  assign older_id      = head_i;
  assign younger_id    = ~head_i;
  assign older_legal   = (count_i >= 2'd1) && rec_i[older_id].valid && !rec_i[older_id].is_malformed;
  assign younger_legal = (count_i == 2'd2) && rec_i[younger_id].valid && !rec_i[younger_id].is_malformed;

  // ---------------------------------------------------------------------------
  // Stage 1: Pure-registered slot claiming (ZERO dependence on dot_issue_fire)
  // ---------------------------------------------------------------------------
  logic [A_SLOTS-1:0]                    a_older_retain;
  logic [A_SLOTS-1:0]                    a_claim_valid;
  logic [A_SLOTS-1:0]                    a_claim_rec;
  logic [A_SLOTS-1:0][1:0]               a_claim_rg;

  logic [A_SLOTS-1:0]                    a_eff_alloc;
  logic [A_SLOTS-1:0]                    a_eff_rec;
  logic [A_SLOTS-1:0][1:0]               a_eff_rg;
  logic [A_SLOTS-1:0][1:0]               a_eff_smem_sent;
  logic [A_SLOTS-1:0][1:0][DOT_ROWS-1:0] a_eff_tmem_sent;
  logic [A_SLOTS-1:0][DOT_ROWS-1:0]      a_eff_sa_sent;
  logic [A_SLOTS-1:0]                    a_prio_slot;

  logic [B_SLOTS-1:0]                    b_claim_valid;
  logic [B_SLOTS-1:0]                    b_claim_rec;
  logic [B_SLOTS-1:0]                    b_eff_alloc;
  logic [B_SLOTS-1:0]                    b_eff_rec;
  logic [B_SLOTS-1:0]                    b_eff_smem_sent;
  logic [B_SLOTS-1:0][DOT_COLS-1:0]      b_eff_sb_sent;

  always_comb begin
    logic s1_beats_s0;

    a_older_retain[0] = older_legal && (a_next_rg_q[older_id] <= 3'd2);
    a_older_retain[1] = older_legal && (a_next_rg_q[older_id] <= 3'd3);

    for (int s = 0; s < A_SLOTS; s++) begin
      a_claim_valid[s] = 1'b0;
      a_claim_rec[s]   = older_id;
      a_claim_rg[s]    = 2'd0;
      if (!a_alloc_q[s]) begin
        if (older_legal
            && (a_next_rg_q[older_id] < 3'd4)
            && (a_next_rg_q[older_id][0] == 1'(s))) begin
          a_claim_valid[s] = 1'b1;
          a_claim_rec[s]   = older_id;
          a_claim_rg[s]    = a_next_rg_q[older_id][1:0];
        end else if (younger_legal
                     && !a_older_retain[s]
                     && (a_next_rg_q[younger_id] < 3'd4)
                     && (a_next_rg_q[younger_id][0] == 1'(s))) begin
          a_claim_valid[s] = 1'b1;
          a_claim_rec[s]   = younger_id;
          a_claim_rg[s]    = a_next_rg_q[younger_id][1:0];
        end
      end

      a_eff_alloc[s]     = a_alloc_q[s] || a_claim_valid[s];
      a_eff_rec[s]       = a_alloc_q[s] ? a_rec_q[s]       : a_claim_rec[s];
      a_eff_rg[s]        = a_alloc_q[s] ? a_rg_q[s]        : a_claim_rg[s];
      a_eff_smem_sent[s] = a_alloc_q[s] ? a_smem_sent_q[s] : 2'b00;
      a_eff_tmem_sent[s] = a_alloc_q[s] ? a_tmem_sent_q[s] : '0;
      a_eff_sa_sent[s]   = a_alloc_q[s] ? a_sa_sent_q[s]   : 8'h00;
    end

    // Priority order between the two A slots: older > younger; within record, lower rg > higher rg
    s1_beats_s0 = a_eff_alloc[1]
                  && (!a_eff_alloc[0]
                      || ((a_eff_rec[1] == older_id) && (a_eff_rec[0] != older_id))
                      || ((a_eff_rec[1] == a_eff_rec[0]) && (a_eff_rg[1] < a_eff_rg[0])));
    a_prio_slot[0] = s1_beats_s0 ? 1'b1 : 1'b0;
    a_prio_slot[1] = s1_beats_s0 ? 1'b0 : 1'b1;

    for (int j = 0; j < B_SLOTS; j++) begin
      b_claim_valid[j] = 1'b0;
      b_claim_rec[j]   = older_id;
      if (!b_alloc_q[j]) begin
        if (older_legal && !b_claimed_q[older_id][j]) begin
          b_claim_valid[j] = 1'b1;
          b_claim_rec[j]   = older_id;
        end else if (younger_legal && !b_claimed_q[younger_id][j]) begin
          b_claim_valid[j] = 1'b1;
          b_claim_rec[j]   = younger_id;
        end
      end

      b_eff_alloc[j]     = b_alloc_q[j] || b_claim_valid[j];
      b_eff_rec[j]       = b_alloc_q[j] ? b_rec_q[j]       : b_claim_rec[j];
      b_eff_smem_sent[j] = b_alloc_q[j] ? b_smem_sent_q[j] : 1'b0;
      b_eff_sb_sent[j]   = b_alloc_q[j] ? b_sb_sent_q[j]   : 4'h0;
    end
  end

  // Connect A and A-scale dependency queries
  for (genvar gs = 0; gs < A_SLOTS; gs++) begin : gen_a_dep_q
    assign q_a_rec_o[gs]  = a_eff_rec[gs];
    assign q_a_rg_o[gs]   = a_eff_rg[gs];
    assign q_sa_rec_o[gs] = a_eff_rec[gs];
  end

  // ---------------------------------------------------------------------------
  // Stage 2: SMEM refill arbiter (older > younger; within command A0 > B > A1..A3)
  // TMEM A generates zero SMEM A reads. A 1-entry hold latch keeps smem_req_*
  // stable while smem_req_valid && !smem_req_ready.
  // ---------------------------------------------------------------------------
  logic                                  smem_cand_valid;
  logic [8:0]                            smem_cand_line;
  vbw_smem_tag_t                         smem_cand_tag;
  logic                                  smem_hold_q;
  logic [8:0]                            smem_hold_line_q;
  vbw_smem_tag_t                         smem_hold_tag_q;
  logic                                  smem_req_fire;
  logic [A_SLOTS-1:0][1:0]               a_smem_grant_mask;
  logic [B_SLOTS-1:0]                    b_smem_grant_mask;

  always_comb begin
    logic rec_id_iter;
    logic rec_is_legal;
    logic slot_pick;

    rec_id_iter     = 1'b0;
    rec_is_legal    = 1'b0;
    slot_pick       = 1'b0;
    smem_cand_valid = 1'b0;
    smem_cand_line  = 9'd0;
    smem_cand_tag   = '0;

    for (int ord = 0; ord < NUM_RECORDS; ord++) begin
      rec_id_iter  = (ord == 0) ? older_id : younger_id;
      rec_is_legal = (ord == 0) ? older_legal : younger_legal;

      if (rec_is_legal) begin
        // Priority 1: SMEM A group 0 (slot 0, rg == 0), half 0 then half 1
        if (!smem_cand_valid
            && !rec_i[rec_id_iter].a_from_tmem
            && a_eff_alloc[0]
            && (a_eff_rec[0] == rec_id_iter)
            && (a_eff_rg[0] == 2'd0)) begin
          if (!a_eff_smem_sent[0][0]) begin
            smem_cand_valid        = 1'b1;
            smem_cand_line         = rec_i[rec_id_iter].a_smem_line;
            smem_cand_tag.rec_id   = rec_id_iter;
            smem_cand_tag.is_b     = 1'b0;
            smem_cand_tag.slot_idx = 4'd0;
            smem_cand_tag.a_half   = 1'b0;
          end else if (!a_eff_smem_sent[0][1]) begin
            smem_cand_valid        = 1'b1;
            smem_cand_line         = rec_i[rec_id_iter].a_smem_line + 9'd1;
            smem_cand_tag.rec_id   = rec_id_iter;
            smem_cand_tag.is_b     = 1'b0;
            smem_cand_tag.slot_idx = 4'd0;
            smem_cand_tag.a_half   = 1'b1;
          end
        end

        // Priority 2: SMEM B[0..15] in ascending slot order
        for (int j = 0; j < B_SLOTS; j++) begin
          if (!smem_cand_valid
              && b_eff_alloc[j]
              && (b_eff_rec[j] == rec_id_iter)
              && !b_eff_smem_sent[j]) begin
            smem_cand_valid        = 1'b1;
            smem_cand_line         = rec_i[rec_id_iter].b_smem_line + {5'd0, 4'(j)};
            smem_cand_tag.rec_id   = rec_id_iter;
            smem_cand_tag.is_b     = 1'b1;
            smem_cand_tag.slot_idx = 4'(j);
            smem_cand_tag.a_half   = 1'b0;
          end
        end

        // Priority 3: SMEM A groups 1..3 in ascending row-group order, half 0 then half 1
        if (!rec_i[rec_id_iter].a_from_tmem) begin
          for (int p = 0; p < A_SLOTS; p++) begin
            slot_pick = a_prio_slot[p];
            if (!smem_cand_valid
                && a_eff_alloc[slot_pick]
                && (a_eff_rec[slot_pick] == rec_id_iter)
                && (a_eff_rg[slot_pick] != 2'd0)) begin
              if (!a_eff_smem_sent[slot_pick][0]) begin
                smem_cand_valid        = 1'b1;
                smem_cand_line         = rec_i[rec_id_iter].a_smem_line
                                         + {6'd0, a_eff_rg[slot_pick], 1'b0};
                smem_cand_tag.rec_id   = rec_id_iter;
                smem_cand_tag.is_b     = 1'b0;
                smem_cand_tag.slot_idx = {3'd0, slot_pick};
                smem_cand_tag.a_half   = 1'b0;
              end else if (!a_eff_smem_sent[slot_pick][1]) begin
                smem_cand_valid        = 1'b1;
                smem_cand_line         = rec_i[rec_id_iter].a_smem_line
                                         + {6'd0, a_eff_rg[slot_pick], 1'b1};
                smem_cand_tag.rec_id   = rec_id_iter;
                smem_cand_tag.is_b     = 1'b0;
                smem_cand_tag.slot_idx = {3'd0, slot_pick};
                smem_cand_tag.a_half   = 1'b1;
              end
            end
          end
        end
      end
    end
  end

  assign smem_req_valid = smem_hold_q ? 1'b1             : smem_cand_valid;
  assign smem_req_line  = smem_hold_q ? smem_hold_line_q : smem_cand_line;
  assign smem_req_tag   = smem_hold_q ? smem_hold_tag_q  : smem_cand_tag;
  assign smem_req_fire  = smem_req_valid && smem_req_ready;

  always_comb begin
    a_smem_grant_mask = '0;
    b_smem_grant_mask = '0;
    if (smem_req_fire) begin
      if (!smem_req_tag.is_b) begin
        a_smem_grant_mask[smem_req_tag.slot_idx[0]][smem_req_tag.a_half] = 1'b1;
      end else begin
        b_smem_grant_mask[smem_req_tag.slot_idx] = 1'b1;
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Stage 3: TMEM read request generation across 4 internal streams
  //   1) C read FIFO (1 bank group)
  //   2) TMEM A prefetch (up to 2 halves simultaneously in opposite bank groups)
  //   3) MXFP4 A-scale prefetch (up to 2 slots in opposite bank groups)
  //   4) MXFP4 B-scale prefetch (up to 4 disjoint 4-bank quadrants)
  // ---------------------------------------------------------------------------
  // Stream 1: C FIFO allocation and request
  logic                                  has_unsent_c;
  logic [1:0]                            unsent_c_idx;
  logic                                  c_cand_valid;
  logic                                  c_cand_rec;
  logic [5:0]                            c_cand_slice;
  logic                                  c_alloc_fire;
  logic                                  c_tgt_valid;
  logic [1:0]                            c_tgt_idx;
  logic                                  c_tgt_rec;
  logic [5:0]                            c_tgt_slice;
  logic [8:0]                            c_tgt_dcol;
  logic [DOT_ROWS-1:0]                   c_tgt_unsent;
  logic                                  c_urgent;

  logic [TMEM_BANKS-1:0]                 c_req_vld;
  logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0] c_req_addr;
  vbw_tc_rd_tag_t [TMEM_BANKS-1:0]       c_req_tag;

  always_comb begin
    logic [1:0] e_idx;

    e_idx        = 2'd0;
    has_unsent_c = 1'b0;
    unsent_c_idx = c_head_q;
    for (int off = 0; off < C_FIFO_DEPTH; off++) begin
      e_idx = c_head_q + 2'(off);
      if (!has_unsent_c && (3'(off) < c_cnt_q) && (c_sent_q[e_idx] != 8'hFF)) begin
        has_unsent_c = 1'b1;
        unsent_c_idx = e_idx;
      end
    end

    c_cand_valid = 1'b0;
    c_cand_rec   = older_id;
    c_cand_slice = 6'd0;
    if (older_legal && rec_i[older_id].acc_en && (c_next_slice_q[older_id] < 7'd64)) begin
      c_cand_valid = 1'b1;
      c_cand_rec   = older_id;
      c_cand_slice = c_next_slice_q[older_id][5:0];
    end else if (younger_legal && rec_i[younger_id].acc_en && (c_next_slice_q[younger_id] < 7'd64)) begin
      c_cand_valid = 1'b1;
      c_cand_rec   = younger_id;
      c_cand_slice = c_next_slice_q[younger_id][5:0];
    end

    q_c_rec_o    = c_cand_rec;
    q_c_slice_o  = c_cand_slice;
  end

  always_comb begin
    logic [8:0] c_col;
    logic [1:0] c_rg;
    logic       c_grp;
    logic [7:0] c_waddr;
    logic [3:0] bk;
    logic       _unused_c_col;

    c_col         = 9'd0;
    c_rg          = 2'd0;
    c_grp         = 1'b0;
    c_waddr       = 8'd0;
    bk            = 4'd0;
    _unused_c_col = 1'b0;

    c_alloc_fire = !has_unsent_c && (c_cnt_q < 3'd4) && c_cand_valid && q_c_dep_ok_i;

    c_tgt_valid  = 1'b0;
    c_tgt_idx    = c_head_q;
    c_tgt_rec    = older_id;
    c_tgt_slice  = 6'd0;
    c_tgt_dcol   = 9'd0;
    c_tgt_unsent = 8'h00;

    if (has_unsent_c) begin
      c_tgt_valid  = 1'b1;
      c_tgt_idx    = unsent_c_idx;
      c_tgt_rec    = c_rec_q[unsent_c_idx];
      c_tgt_slice  = c_slice_q[unsent_c_idx];
      c_tgt_dcol   = c_dcol_q[unsent_c_idx];
      c_tgt_unsent = ~c_sent_q[unsent_c_idx];
    end else if (c_alloc_fire) begin
      c_tgt_valid  = 1'b1;
      c_tgt_idx    = c_tail_q;
      c_tgt_rec    = c_cand_rec;
      c_tgt_slice  = c_cand_slice;
      c_tgt_dcol   = rec_i[c_cand_rec].d_tmem_col;
      c_tgt_unsent = 8'hFF;
    end

    c_urgent = c_tgt_valid
               && exec_valid_i
               && (c_tgt_rec == exec_rec_i)
               && (c_tgt_slice == exec_slice_i);

    c_req_vld  = '0;
    c_req_addr = '0;
    c_req_tag  = '0;

    if (c_tgt_valid) begin
      c_col         = c_tgt_dcol + {3'd0, c_tgt_slice[3:0], 2'b00};
      c_rg          = c_tgt_slice[5:4];
      c_grp         = c_col[2] ^ c_rg[0];
      c_waddr       = {c_rg, c_col[8:3]};
      _unused_c_col = &{1'b0, c_col[1:0]};
      for (int r = 0; r < DOT_ROWS; r++) begin
        bk                = {c_grp, 3'(r)};
        c_req_vld[bk]     = c_tgt_unsent[r];
        c_req_addr[bk]    = c_waddr;
        c_req_tag[bk]     = '{
          kind:     TC_RD_C,
          rec_id:   c_tgt_rec,
          slot_idx: {2'd0, c_tgt_idx},
          half_idx: 1'b0,
          cell_idx: 2'd0,
          lane_idx: 3'(r)
        };
      end
    end
  end

  // Stream 2: TMEM A prefetch (independently populates both bank groups 0 and 1)
  logic [TMEM_BANKS-1:0]                 a_req_vld;
  logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0] a_req_addr;
  vbw_tc_rd_tag_t [TMEM_BANKS-1:0]       a_req_tag;
  logic [TMEM_BANKS-1:0]                 a_req_for_exec;

  always_comb begin
    logic       slot_pick;
    logic       grp_claimed;
    logic [8:0] a_col0;
    logic [8:0] a_col1;
    logic       grp0;
    logic       h_sel;
    logic [8:0] col_h;
    logic [7:0] unsent_h;
    logic       dep_h;
    logic       is_exec_a;
    logic [3:0] bk;
    logic       _unused_a_col;

    slot_pick      = 1'b0;
    grp_claimed    = 1'b0;
    a_col0         = 9'd0;
    a_col1         = 9'd0;
    grp0           = 1'b0;
    h_sel          = 1'b0;
    col_h          = 9'd0;
    unsent_h       = 8'h00;
    dep_h          = 1'b0;
    is_exec_a      = 1'b0;
    bk             = 4'd0;
    _unused_a_col  = 1'b0;

    a_req_vld      = '0;
    a_req_addr     = '0;
    a_req_tag      = '0;
    a_req_for_exec = '0;

    for (int grp = 0; grp < TMEM_GROUPS; grp++) begin
      grp_claimed = 1'b0;
      for (int p = 0; p < A_SLOTS; p++) begin
        slot_pick = a_prio_slot[p];
        if (!grp_claimed
            && a_eff_alloc[slot_pick]
            && rec_i[a_eff_rec[slot_pick]].a_from_tmem) begin
          a_col0        = rec_i[a_eff_rec[slot_pick]].a_tmem_col;
          a_col1        = a_col0 + 9'd4;
          grp0          = a_col0[2] ^ a_eff_rg[slot_pick][0];
          h_sel         = (1'(grp) == grp0) ? 1'b0 : 1'b1;
          col_h         = h_sel ? a_col1 : a_col0;
          _unused_a_col = &{1'b0, a_col0[1:0], a_col1[2:0], col_h[2:0]};
          unsent_h      = ~a_eff_tmem_sent[slot_pick][h_sel];
          dep_h    = h_sel ? q_a_h1_dep_ok_i[slot_pick] : q_a_h0_dep_ok_i[slot_pick];

          if ((|unsent_h) && dep_h) begin
            grp_claimed = 1'b1;
            is_exec_a   = exec_valid_i
                          && (a_eff_rec[slot_pick] == exec_rec_i)
                          && (a_eff_rg[slot_pick] == exec_slice_i[5:4]);
            for (int r = 0; r < DOT_ROWS; r++) begin
              bk                 = {1'(grp), 3'(r)};
              a_req_vld[bk]      = unsent_h[r];
              a_req_addr[bk]     = {a_eff_rg[slot_pick], col_h[8:3]};
              a_req_for_exec[bk] = is_exec_a;
              a_req_tag[bk]      = '{
                kind:     TC_RD_A,
                rec_id:   a_eff_rec[slot_pick],
                slot_idx: {3'd0, slot_pick},
                half_idx: h_sel,
                cell_idx: 2'd0,
                lane_idx: 3'(r)
              };
            end
          end
        end
      end
    end
  end

  // Stream 3: MXFP4 A-scale prefetch (up to 2 slots across the 2 bank groups)
  logic [TMEM_BANKS-1:0]                 sa_req_vld;
  logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0] sa_req_addr;
  vbw_tc_rd_tag_t [TMEM_BANKS-1:0]       sa_req_tag;
  logic [TMEM_BANKS-1:0]                 sa_req_for_exec;

  always_comb begin
    logic       slot_pick;
    logic       grp_claimed;
    logic [8:0] sa_col;
    logic       sa_grp;
    logic [7:0] unsent_sa;
    logic       is_exec_sa;
    logic [3:0] bk;

    slot_pick       = 1'b0;
    grp_claimed     = 1'b0;
    sa_col          = 9'd0;
    sa_grp          = 1'b0;
    unsent_sa       = 8'h00;
    is_exec_sa      = 1'b0;
    bk              = 4'd0;

    sa_req_vld      = '0;
    sa_req_addr     = '0;
    sa_req_tag      = '0;
    sa_req_for_exec = '0;

    for (int grp = 0; grp < TMEM_GROUPS; grp++) begin
      grp_claimed = 1'b0;
      for (int p = 0; p < A_SLOTS; p++) begin
        slot_pick = a_prio_slot[p];
        if (!grp_claimed
            && a_eff_alloc[slot_pick]
            && rec_i[a_eff_rec[slot_pick]].is_fp4
            && q_sa_dep_ok_i[slot_pick]) begin
          sa_col    = rec_i[a_eff_rec[slot_pick]].scale_a_col;
          sa_grp    = sa_col[2] ^ a_eff_rg[slot_pick][0];
          unsent_sa = ~a_eff_sa_sent[slot_pick];
          if ((sa_grp == 1'(grp)) && (|unsent_sa)) begin
            grp_claimed = 1'b1;
            is_exec_sa  = exec_valid_i
                          && (a_eff_rec[slot_pick] == exec_rec_i)
                          && (a_eff_rg[slot_pick] == exec_slice_i[5:4]);
            for (int r = 0; r < DOT_ROWS; r++) begin
              bk                  = {1'(grp), 3'(r)};
              sa_req_vld[bk]      = unsent_sa[r];
              sa_req_addr[bk]     = {a_eff_rg[slot_pick], sa_col[8:3]};
              sa_req_for_exec[bk] = is_exec_sa;
              sa_req_tag[bk]      = '{
                kind:     TC_RD_SA,
                rec_id:   a_eff_rec[slot_pick],
                slot_idx: {3'd0, slot_pick},
                half_idx: 1'b0,
                cell_idx: sa_col[1:0],
                lane_idx: 3'(r)
              };
            end
          end
        end
      end
    end
  end

  // Stream 4: MXFP4 B-scale prefetch (up to 4 disjoint 4-bank quadrants)
  logic [TMEM_BANKS-1:0]                 sb_req_vld;
  logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0] sb_req_addr;
  vbw_tc_rd_tag_t [TMEM_BANKS-1:0]       sb_req_tag;
  logic [TMEM_BANKS-1:0]                 sb_req_for_exec;

  always_comb begin
    logic       q_picked;
    logic [3:0] q_slot;
    logic       q_rec;
    logic       q_is_exec;
    logic [3:0] j4;
    logic [8:0] sb_col;
    logic       sb_grp;
    logic       sb_dep_j;
    logic       j_is_exec;
    logic       rec_iter;
    logic       rec_leg;
    logic [3:0] bk;

    q_picked        = 1'b0;
    q_slot          = 4'd0;
    q_rec           = older_id;
    q_is_exec       = 1'b0;
    j4              = 4'd0;
    sb_col          = 9'd0;
    sb_grp          = 1'b0;
    sb_dep_j        = 1'b0;
    j_is_exec       = 1'b0;
    rec_iter        = 1'b0;
    rec_leg         = 1'b0;
    bk              = 4'd0;

    sb_req_vld      = '0;
    sb_req_addr     = '0;
    sb_req_tag      = '0;
    sb_req_for_exec = '0;

    // Pick one eligible B-scale slot per disjoint 4-bank quadrant {grp, hg, c[1:0]}
    // Priority within quadrant: current exec_slice > older (lowest j) > younger (lowest j)
    for (int grp = 0; grp < TMEM_GROUPS; grp++) begin
      for (int hg = 0; hg < 2; hg++) begin
        q_picked  = 1'b0;
        q_slot    = 4'd0;
        q_rec     = older_id;
        q_is_exec = 1'b0;

        // First check if current exec_slice's B slot maps to this quadrant and needs B-scales
        if (exec_valid_i && rec_i[exec_rec_i].is_fp4) begin
          j4       = exec_slice_i[3:0];
          sb_col   = rec_i[exec_rec_i].scale_b_col + {8'd0, j4[3]};
          sb_grp   = sb_col[2] ^ j4[1];
          sb_dep_j = sb_half_dep_ok_i[exec_rec_i][j4[3]];
          if (b_eff_alloc[j4]
              && (b_eff_rec[j4] == exec_rec_i)
              && (b_eff_sb_sent[j4] != 4'hF)
              && (sb_grp == 1'(grp))
              && (j4[0] == 1'(hg))
              && sb_dep_j) begin
            q_picked  = 1'b1;
            q_slot    = j4;
            q_rec     = exec_rec_i;
            q_is_exec = 1'b1;
          end
        end

        // Otherwise pick oldest command, lowest j in this quadrant whose dependency is clear
        for (int ord = 0; ord < NUM_RECORDS; ord++) begin
          rec_iter = (ord == 0) ? older_id : younger_id;
          rec_leg  = (ord == 0) ? older_legal : younger_legal;
          if (rec_leg && rec_i[rec_iter].is_fp4) begin
            for (int j = 0; j < B_SLOTS; j++) begin
              j4       = 4'(j);
              sb_col   = rec_i[rec_iter].scale_b_col + {8'd0, j4[3]};
              sb_grp   = sb_col[2] ^ j4[1];
              sb_dep_j = sb_half_dep_ok_i[rec_iter][j4[3]];
              if (!q_picked
                  && b_eff_alloc[j]
                  && (b_eff_rec[j] == rec_iter)
                  && (b_eff_sb_sent[j] != 4'hF)
                  && (sb_grp == 1'(grp))
                  && (j4[0] == 1'(hg))
                  && sb_dep_j) begin
                q_picked  = 1'b1;
                q_slot    = j4;
                q_rec     = rec_iter;
                j_is_exec = exec_valid_i
                            && (rec_iter == exec_rec_i)
                            && (j4 == exec_slice_i[3:0]);
                q_is_exec = j_is_exec;
              end
            end
          end
        end

        if (q_picked) begin
          sb_col = rec_i[q_rec].scale_b_col + {8'd0, q_slot[3]};
          for (int c = 0; c < DOT_COLS; c++) begin
            bk                  = {1'(grp), 1'(hg), 2'(c)};
            sb_req_vld[bk]      = !b_eff_sb_sent[q_slot][c];
            sb_req_addr[bk]     = {q_slot[2:1], sb_col[8:3]};
            sb_req_for_exec[bk] = q_is_exec;
            sb_req_tag[bk]      = '{
              kind:     TC_RD_SB,
              rec_id:   q_rec,
              slot_idx: q_slot,
              half_idx: 1'b0,
              cell_idx: sb_col[1:0],
              lane_idx: {1'b0, 2'(c)}
            };
          end
        end
      end
    end
  end

  // Per-bank TC read stream mux:
  //   0) Urgent C (for current exec_slice itself)
  //   1) Current exec_slice's own missing TMEM A > A-scale > B-scale
  //   2) C prefetch
  //   3) TMEM A prefetch
  //   4) A-scale prefetch
  //   5) B-scale prefetch
  vbw_tc_rd_kind_e [TMEM_BANKS-1:0]      bank_rd_sel_kind;
  logic [C_FIFO_DEPTH-1:0][DOT_ROWS-1:0] c_grant_row_mask;
  logic [A_SLOTS-1:0][1:0][DOT_ROWS-1:0] a_tmem_grant_mask;
  logic [A_SLOTS-1:0][DOT_ROWS-1:0]      a_sa_grant_mask;
  logic [B_SLOTS-1:0][DOT_COLS-1:0]      b_sb_grant_mask;

  always_comb begin
    tc_rd_req_valid = '0;
    tc_rd_req_addr  = '0;
    tc_rd_req_tag   = '0;
    for (int b = 0; b < TMEM_BANKS; b++) begin
      bank_rd_sel_kind[b] = TC_RD_C;
    end

    for (int b = 0; b < TMEM_BANKS; b++) begin
      if (c_req_vld[b] && c_urgent) begin
        tc_rd_req_valid[b]  = 1'b1;
        tc_rd_req_addr[b]   = c_req_addr[b];
        tc_rd_req_tag[b]    = TC_RD_TAG_W'(c_req_tag[b]);
        bank_rd_sel_kind[b] = TC_RD_C;
      end else if (a_req_vld[b] && a_req_for_exec[b]) begin
        tc_rd_req_valid[b]  = 1'b1;
        tc_rd_req_addr[b]   = a_req_addr[b];
        tc_rd_req_tag[b]    = TC_RD_TAG_W'(a_req_tag[b]);
        bank_rd_sel_kind[b] = TC_RD_A;
      end else if (sa_req_vld[b] && sa_req_for_exec[b]) begin
        tc_rd_req_valid[b]  = 1'b1;
        tc_rd_req_addr[b]   = sa_req_addr[b];
        tc_rd_req_tag[b]    = TC_RD_TAG_W'(sa_req_tag[b]);
        bank_rd_sel_kind[b] = TC_RD_SA;
      end else if (sb_req_vld[b] && sb_req_for_exec[b]) begin
        tc_rd_req_valid[b]  = 1'b1;
        tc_rd_req_addr[b]   = sb_req_addr[b];
        tc_rd_req_tag[b]    = TC_RD_TAG_W'(sb_req_tag[b]);
        bank_rd_sel_kind[b] = TC_RD_SB;
      end else if (c_req_vld[b]) begin
        tc_rd_req_valid[b]  = 1'b1;
        tc_rd_req_addr[b]   = c_req_addr[b];
        tc_rd_req_tag[b]    = TC_RD_TAG_W'(c_req_tag[b]);
        bank_rd_sel_kind[b] = TC_RD_C;
      end else if (a_req_vld[b]) begin
        tc_rd_req_valid[b]  = 1'b1;
        tc_rd_req_addr[b]   = a_req_addr[b];
        tc_rd_req_tag[b]    = TC_RD_TAG_W'(a_req_tag[b]);
        bank_rd_sel_kind[b] = TC_RD_A;
      end else if (sa_req_vld[b]) begin
        tc_rd_req_valid[b]  = 1'b1;
        tc_rd_req_addr[b]   = sa_req_addr[b];
        tc_rd_req_tag[b]    = TC_RD_TAG_W'(sa_req_tag[b]);
        bank_rd_sel_kind[b] = TC_RD_SA;
      end else if (sb_req_vld[b]) begin
        tc_rd_req_valid[b]  = 1'b1;
        tc_rd_req_addr[b]   = sb_req_addr[b];
        tc_rd_req_tag[b]    = TC_RD_TAG_W'(sb_req_tag[b]);
        bank_rd_sel_kind[b] = TC_RD_SB;
      end
    end
  end

  always_comb begin
    logic bank_fire;

    bank_fire         = 1'b0;
    tc_c_rd_grant_o   = '0;
    tc_a_rd_grant_o   = '0;
    tc_sa_rd_grant_o  = '0;
    tc_sb_rd_grant_o  = '0;

    c_grant_row_mask  = '0;
    a_tmem_grant_mask = '0;
    a_sa_grant_mask   = '0;
    b_sb_grant_mask   = '0;

    for (int b = 0; b < TMEM_BANKS; b++) begin
      bank_fire = tc_rd_req_valid[b] && tc_rd_req_ready[b];
      if (bank_fire) begin
        case (bank_rd_sel_kind[b])
          TC_RD_C: begin
            tc_c_rd_grant_o[b] = 1'b1;
            c_grant_row_mask[c_req_tag[b].slot_idx[1:0]][c_req_tag[b].lane_idx] = 1'b1;
          end
          TC_RD_A: begin
            tc_a_rd_grant_o[b] = 1'b1;
            a_tmem_grant_mask[a_req_tag[b].slot_idx[0]]
                             [a_req_tag[b].half_idx]
                             [a_req_tag[b].lane_idx] = 1'b1;
          end
          TC_RD_SA: begin
            tc_sa_rd_grant_o[b] = 1'b1;
            a_sa_grant_mask[sa_req_tag[b].slot_idx[0]][sa_req_tag[b].lane_idx] = 1'b1;
          end
          default: begin
            tc_sb_rd_grant_o[b] = 1'b1;
            b_sb_grant_mask[sb_req_tag[b].slot_idx][sb_req_tag[b].lane_idx[1:0]] = 1'b1;
          end
        endcase
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Stage 4: Response demux (SMEM + 16-bank TMEM read returns -> buffer writes)
  // ---------------------------------------------------------------------------
  vbw_tc_rd_tag_t [TMEM_BANKS-1:0]       tmem_rsp_tag;
  logic [A_SLOTS-1:0][1:0]               a_smem_rsp_mask;
  logic [B_SLOTS-1:0]                    b_smem_rsp_mask;
  logic [C_FIFO_DEPTH-1:0][DOT_ROWS-1:0] c_rsp_row_mask;
  logic [A_SLOTS-1:0][1:0][DOT_ROWS-1:0] a_tmem_rsp_mask;
  logic [A_SLOTS-1:0][DOT_ROWS-1:0]      a_sa_rsp_mask;
  logic [B_SLOTS-1:0][DOT_COLS-1:0]      b_sb_rsp_mask;

  logic [C_FIFO_DEPTH-1:0][DOT_ROWS-1:0][127:0] c_rsp_wr_data;
  logic [A_SLOTS-1:0][1:0][DOT_ROWS-1:0][127:0] a_tmem_rsp_wr_data;
  logic [A_SLOTS-1:0][DOT_ROWS-1:0][15:0]       a_sa_rsp_wr_data;
  logic [B_SLOTS-1:0][DOT_COLS-1:0][15:0]       b_sb_rsp_wr_data;

  function automatic logic [15:0] extract_scale16(
    input logic [127:0] word128,
    input logic [1:0]   cell_idx
  );
    logic _unused_fn;
    _unused_fn = &{1'b0, word128[127:112], word128[95:80], word128[63:48], word128[31:16]};
    case (cell_idx)
      2'd0:    return word128[15:0];
      2'd1:    return word128[47:32];
      2'd2:    return word128[79:64];
      default: return word128[111:96];
    endcase
  endfunction

  always_comb begin
    logic [3:0] b0;
    logic [3:0] b1;
    logic [3:0] j4;
    logic       m0;
    logic       m1;

    b0 = 4'd0;
    b1 = 4'd0;
    j4 = 4'd0;
    m0 = 1'b0;
    m1 = 1'b0;

    for (int b = 0; b < TMEM_BANKS; b++) begin
      tmem_rsp_tag[b] = vbw_tc_rd_tag_t'(tc_rd_rsp_tag[b][$bits(vbw_tc_rd_tag_t)-1:0]);
    end

    a_smem_rsp_mask = '0;
    b_smem_rsp_mask = '0;
    if (smem_rsp_valid) begin
      if (!smem_rsp_tag.is_b) begin
        a_smem_rsp_mask[smem_rsp_tag.slot_idx[0]][smem_rsp_tag.a_half] = 1'b1;
      end else begin
        b_smem_rsp_mask[smem_rsp_tag.slot_idx] = 1'b1;
      end
    end

    // C returns: row r only ever comes from bank r (group 0) or bank 8+r (group 1)
    c_rsp_row_mask = '0;
    c_rsp_wr_data  = '0;
    for (int e = 0; e < C_FIFO_DEPTH; e++) begin
      for (int r = 0; r < DOT_ROWS; r++) begin
        b0 = {1'b0, 3'(r)};
        b1 = {1'b1, 3'(r)};
        m0 = tc_rd_rsp_valid[b0]
             && (tmem_rsp_tag[b0].kind == TC_RD_C)
             && (tmem_rsp_tag[b0].slot_idx[1:0] == 2'(e));
        m1 = tc_rd_rsp_valid[b1]
             && (tmem_rsp_tag[b1].kind == TC_RD_C)
             && (tmem_rsp_tag[b1].slot_idx[1:0] == 2'(e));
        c_rsp_row_mask[e][r] = m0 || m1;
        c_rsp_wr_data[e][r]  = m0 ? tc_rd_rsp_data[b0] : tc_rd_rsp_data[b1];
      end
    end

    // TMEM A and A-scale returns: row r only ever comes from bank r or bank 8+r
    a_tmem_rsp_mask    = '0;
    a_tmem_rsp_wr_data = '0;
    a_sa_rsp_mask      = '0;
    a_sa_rsp_wr_data   = '0;
    for (int s = 0; s < A_SLOTS; s++) begin
      for (int r = 0; r < DOT_ROWS; r++) begin
        b0 = {1'b0, 3'(r)};
        b1 = {1'b1, 3'(r)};
        for (int h = 0; h < 2; h++) begin
          m0 = tc_rd_rsp_valid[b0]
               && (tmem_rsp_tag[b0].kind == TC_RD_A)
               && (tmem_rsp_tag[b0].slot_idx[0] == 1'(s))
               && (tmem_rsp_tag[b0].half_idx == 1'(h));
          m1 = tc_rd_rsp_valid[b1]
               && (tmem_rsp_tag[b1].kind == TC_RD_A)
               && (tmem_rsp_tag[b1].slot_idx[0] == 1'(s))
               && (tmem_rsp_tag[b1].half_idx == 1'(h));
          a_tmem_rsp_mask[s][h][r]    = m0 || m1;
          a_tmem_rsp_wr_data[s][h][r] = m0 ? tc_rd_rsp_data[b0] : tc_rd_rsp_data[b1];
        end

        m0 = tc_rd_rsp_valid[b0]
             && (tmem_rsp_tag[b0].kind == TC_RD_SA)
             && (tmem_rsp_tag[b0].slot_idx[0] == 1'(s));
        m1 = tc_rd_rsp_valid[b1]
             && (tmem_rsp_tag[b1].kind == TC_RD_SA)
             && (tmem_rsp_tag[b1].slot_idx[0] == 1'(s));
        a_sa_rsp_mask[s][r]    = m0 || m1;
        a_sa_rsp_wr_data[s][r] = m0
            ? extract_scale16(tc_rd_rsp_data[b0], tmem_rsp_tag[b0].cell_idx)
            : extract_scale16(tc_rd_rsp_data[b1], tmem_rsp_tag[b1].cell_idx);
      end
    end

    // B-scale returns: (j, c) only ever comes from bank {0, j[0], c} or {1, j[0], c}
    b_sb_rsp_mask    = '0;
    b_sb_rsp_wr_data = '0;
    for (int j = 0; j < B_SLOTS; j++) begin
      j4 = 4'(j);
      for (int c = 0; c < DOT_COLS; c++) begin
        b0 = {1'b0, j4[0], 2'(c)};
        b1 = {1'b1, j4[0], 2'(c)};
        m0 = tc_rd_rsp_valid[b0]
             && (tmem_rsp_tag[b0].kind == TC_RD_SB)
             && (tmem_rsp_tag[b0].slot_idx == j4);
        m1 = tc_rd_rsp_valid[b1]
             && (tmem_rsp_tag[b1].kind == TC_RD_SB)
             && (tmem_rsp_tag[b1].slot_idx == j4);
        b_sb_rsp_mask[j][c]    = m0 || m1;
        b_sb_rsp_wr_data[j][c] = m0
            ? extract_scale16(tc_rd_rsp_data[b0], tmem_rsp_tag[b0].cell_idx)
            : extract_scale16(tc_rd_rsp_data[b1], tmem_rsp_tag[b1].cell_idx);
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Stage 5: Dot issue readiness, 1-edge SMEM forwarding, and stall breakdown
  // ---------------------------------------------------------------------------
  logic              exec_a_slot;
  logic [3:0]        exec_b_slot;
  vbw_cmd_rec_t      exec_rec_desc;
  logic              a_owned;
  logic              b_owned;
  logic              a_fwd_h0;
  logic              a_fwd_h1;
  logic              b_fwd;
  logic [1:0]        a_smem_rcvd_eff;
  logic              b_smem_rcvd_eff;
  logic              a_h0_ready;
  logic              a_h1_ready;
  logic              a_data_ready;
  logic              a_scale_ready;
  logic              a_ready_eff;
  logic              b_data_ready;
  logic              b_scale_ready;
  logic              b_ready_eff;
  logic              c_ready;
  logic              dep_blocked_exec;

  assign exec_a_slot   = exec_slice_i[4];
  assign exec_b_slot   = exec_slice_i[3:0];
  assign exec_rec_desc = rec_i[exec_rec_i];

  assign a_owned = a_alloc_q[exec_a_slot]
                   && (a_rec_q[exec_a_slot] == exec_rec_i)
                   && (a_rg_q[exec_a_slot] == exec_slice_i[5:4]);
  assign b_owned = b_alloc_q[exec_b_slot]
                   && (b_rec_q[exec_b_slot] == exec_rec_i);

  // 1-edge grant-to-usable SMEM return forwarding
  assign a_fwd_h0 = exec_valid_i
                    && !exec_rec_desc.a_from_tmem
                    && smem_rsp_valid
                    && !smem_rsp_tag.is_b
                    && (smem_rsp_tag.rec_id == exec_rec_i)
                    && (smem_rsp_tag.slot_idx[0] == exec_a_slot)
                    && !smem_rsp_tag.a_half;
  assign a_fwd_h1 = exec_valid_i
                    && !exec_rec_desc.a_from_tmem
                    && smem_rsp_valid
                    && !smem_rsp_tag.is_b
                    && (smem_rsp_tag.rec_id == exec_rec_i)
                    && (smem_rsp_tag.slot_idx[0] == exec_a_slot)
                    &&  smem_rsp_tag.a_half;
  assign b_fwd    = exec_valid_i
                    && smem_rsp_valid
                    && smem_rsp_tag.is_b
                    && (smem_rsp_tag.rec_id == exec_rec_i)
                    && (smem_rsp_tag.slot_idx == exec_b_slot);

  assign a_smem_rcvd_eff = a_smem_rcvd_q[exec_a_slot] | {a_fwd_h1, a_fwd_h0};
  assign b_smem_rcvd_eff = b_smem_rcvd_q[exec_b_slot] | b_fwd;

  assign a_h0_ready    = a_owned && (&a_tmem_rcvd_q[exec_a_slot][0]);
  assign a_h1_ready    = a_owned && (&a_tmem_rcvd_q[exec_a_slot][1]);
  assign a_data_ready  = exec_rec_desc.a_from_tmem
                         ? (a_h0_ready && a_h1_ready)
                         : (a_owned && (&a_smem_rcvd_eff));
  assign a_scale_ready = exec_rec_desc.is_fp4
                         ? (a_owned && (&a_sa_rcvd_q[exec_a_slot]))
                         : 1'b1;
  assign a_ready_eff   = a_data_ready && a_scale_ready;

  assign b_data_ready  = b_owned && b_smem_rcvd_eff;
  assign b_scale_ready = exec_rec_desc.is_fp4
                         ? (b_owned && (&b_sb_rcvd_q[exec_b_slot]))
                         : 1'b1;
  assign b_ready_eff   = b_data_ready && b_scale_ready;

  assign c_ready = exec_rec_desc.acc_en
                   ? ((c_cnt_q != 3'd0)
                      && (c_rec_q[c_head_q] == exec_rec_i)
                      && (c_slice_q[c_head_q] == exec_slice_i)
                      && (&c_rcvd_q[c_head_q]))
                   : 1'b1;

  assign operands_ready_o = exec_valid_i && a_ready_eff && b_ready_eff && c_ready;
  assign dot_issue_fire_o = operands_ready_o && d_credit_avail_i;

  logic a_exec_slot_avail;
  logic b_exec_slot_avail;

  assign a_exec_slot_avail = a_eff_alloc[exec_a_slot]
                             && (a_eff_rec[exec_a_slot] == exec_rec_i)
                             && (a_eff_rg[exec_a_slot] == exec_slice_i[5:4]);
  assign b_exec_slot_avail = b_eff_alloc[exec_b_slot]
                             && (b_eff_rec[exec_b_slot] == exec_rec_i);

  assign dep_blocked_exec =
      (exec_rec_desc.acc_en && !c_ready && !exec_c_dep_ok_i)
      || (exec_rec_desc.a_from_tmem && a_exec_slot_avail
          && ((!a_h0_ready && !exec_a_h0_dep_ok_i) || (!a_h1_ready && !exec_a_h1_dep_ok_i)))
      || (exec_rec_desc.is_fp4 && a_exec_slot_avail && !a_scale_ready && !exec_sa_dep_ok_i)
      || (exec_rec_desc.is_fp4 && b_exec_slot_avail && !b_scale_ready && !exec_sb_dep_ok_i);

  assign stall_no_d_credit_o     = exec_valid_i && !dot_issue_fire_o && operands_ready_o;
  assign stall_cross_cmd_dep_o   = exec_valid_i && !dot_issue_fire_o && !operands_ready_o
                                   && dep_blocked_exec;
  assign stall_missing_operand_o = exec_valid_i && !dot_issue_fire_o && !operands_ready_o
                                   && !dep_blocked_exec;

  // Dot operand muxing with SMEM forwarding
  assign dot_is_fp4_o = exec_rec_desc.is_fp4;
  assign dot_acc_en_o = exec_rec_desc.acc_en;
  assign dot_tag_o    = '{
    rec_id:     exec_rec_i,
    slice_idx:  exec_slice_i,
    d_base_col: exec_rec_desc.d_tmem_col
  };

  always_comb begin
    for (int r = 0; r < 4; r++) begin
      dot_a_o[r]     = a_fwd_h0 ? smem_rsp_data[256*r +: 256] : a_data_q[exec_a_slot][r];
      dot_a_o[r + 4] = a_fwd_h1 ? smem_rsp_data[256*r +: 256] : a_data_q[exec_a_slot][r + 4];
    end
    for (int c = 0; c < DOT_COLS; c++) begin
      dot_b_o[c]  = b_fwd ? smem_rsp_data[256*c +: 256] : b_data_q[exec_b_slot][c];
      dot_sb_o[c] = exec_rec_desc.is_fp4 ? b_scale_q[exec_b_slot][c] : 16'd0;
    end
    for (int r = 0; r < DOT_ROWS; r++) begin
      dot_sa_o[r] = exec_rec_desc.is_fp4 ? a_scale_q[exec_a_slot][r] : 16'd0;
      for (int c = 0; c < DOT_COLS; c++) begin
        dot_c_o[r][c] = exec_rec_desc.acc_en
            ? c_data_q[c_head_q][r][32*c +: 32]
            : 32'h0000_0000;
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Stage 6: Registered slot release, claim, grant, response, and FIFO updates
  // ---------------------------------------------------------------------------
  logic [A_SLOTS-1:0] a_release;
  logic [B_SLOTS-1:0] b_release;
  logic               c_pop;
  logic               c_push;

  always_comb begin
    for (int s = 0; s < A_SLOTS; s++) begin
      a_release[s] = dot_issue_fire_o
                     && (exec_slice_i[3:0] == 4'd15)
                     && (exec_slice_i[4] == 1'(s));
    end
    for (int j = 0; j < B_SLOTS; j++) begin
      b_release[j] = dot_issue_fire_o
                     && (exec_slice_i[5:4] == 2'd3)
                     && (exec_slice_i[3:0] == 4'(j));
    end
    c_pop  = dot_issue_fire_o && exec_rec_desc.acc_en;
    c_push = c_alloc_fire;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      smem_hold_q      <= 1'b0;
      smem_hold_line_q <= 9'd0;
      smem_hold_tag_q  <= '0;

      a_alloc_q      <= '0;
      a_rec_q        <= '0;
      a_rg_q         <= '0;
      a_smem_sent_q  <= '0;
      a_smem_rcvd_q  <= '0;
      a_tmem_sent_q  <= '0;
      a_tmem_rcvd_q  <= '0;
      a_sa_sent_q    <= '0;
      a_sa_rcvd_q    <= '0;
      a_next_rg_q    <= '0;

      b_alloc_q      <= '0;
      b_rec_q        <= '0;
      b_smem_sent_q  <= '0;
      b_smem_rcvd_q  <= '0;
      b_sb_sent_q    <= '0;
      b_sb_rcvd_q    <= '0;
      b_claimed_q    <= '0;

      c_rec_q        <= '0;
      c_slice_q      <= '0;
      c_dcol_q       <= '0;
      c_sent_q       <= '0;
      c_rcvd_q       <= '0;
      c_head_q       <= 2'd0;
      c_tail_q       <= 2'd0;
      c_cnt_q        <= 3'd0;
      c_next_slice_q <= '0;
    end else begin
      // Hold SMEM request payload stable across backpressure
      if (smem_req_valid && !smem_req_ready) begin
        smem_hold_q      <= 1'b1;
        smem_hold_line_q <= smem_req_line;
        smem_hold_tag_q  <= smem_req_tag;
      end else if (smem_req_fire) begin
        smem_hold_q      <= 1'b0;
      end

      // Per-record progress cursors (accept init vs slot claims / C alloc)
      for (int r = 0; r < NUM_RECORDS; r++) begin
        if (rec_accept_valid_i && (rec_accept_id_i == 1'(r))) begin
          a_next_rg_q[r]    <= rec_accept_malformed_i ? 3'd4    : 3'd0;
          b_claimed_q[r]    <= rec_accept_malformed_i ? 16'hFFFF : 16'd0;
          c_next_slice_q[r] <= rec_accept_malformed_i ? 7'd64   : 7'd0;
        end else begin
          if ((a_claim_valid[0] && (a_claim_rec[0] == 1'(r)))
              || (a_claim_valid[1] && (a_claim_rec[1] == 1'(r)))) begin
            a_next_rg_q[r] <= a_next_rg_q[r] + 3'd1;
          end
          for (int j = 0; j < B_SLOTS; j++) begin
            if (b_claim_valid[j] && (b_claim_rec[j] == 1'(r))) begin
              b_claimed_q[r][j] <= 1'b1;
            end
          end
          if (c_push && (c_cand_rec == 1'(r))) begin
            c_next_slice_q[r] <= c_next_slice_q[r] + 7'd1;
          end
        end
      end

      // A ping-pong slots
      for (int s = 0; s < A_SLOTS; s++) begin
        if (a_claim_valid[s]) begin
          a_alloc_q[s]     <= 1'b1;
          a_rec_q[s]       <= a_claim_rec[s];
          a_rg_q[s]        <= a_claim_rg[s];
          a_smem_sent_q[s] <= a_smem_grant_mask[s];
          a_smem_rcvd_q[s] <= 2'b00;
          a_tmem_sent_q[s] <= a_tmem_grant_mask[s];
          a_tmem_rcvd_q[s] <= '0;
          a_sa_sent_q[s]   <= a_sa_grant_mask[s];
          a_sa_rcvd_q[s]   <= 8'h00;
        end else if (a_release[s]) begin
          a_alloc_q[s]     <= 1'b0;
          a_smem_sent_q[s] <= 2'b00;
          a_smem_rcvd_q[s] <= 2'b00;
          a_tmem_sent_q[s] <= '0;
          a_tmem_rcvd_q[s] <= '0;
          a_sa_sent_q[s]   <= 8'h00;
          a_sa_rcvd_q[s]   <= 8'h00;
        end else if (a_alloc_q[s]) begin
          a_smem_sent_q[s] <= a_smem_sent_q[s] | a_smem_grant_mask[s];
          a_smem_rcvd_q[s] <= a_smem_rcvd_q[s] | a_smem_rsp_mask[s];
          a_tmem_sent_q[s] <= a_tmem_sent_q[s] | a_tmem_grant_mask[s];
          a_tmem_rcvd_q[s] <= a_tmem_rcvd_q[s] | a_tmem_rsp_mask[s];
          a_sa_sent_q[s]   <= a_sa_sent_q[s]   | a_sa_grant_mask[s];
          a_sa_rcvd_q[s]   <= a_sa_rcvd_q[s]   | a_sa_rsp_mask[s];
        end
      end

      // B tile slots
      for (int j = 0; j < B_SLOTS; j++) begin
        if (b_claim_valid[j]) begin
          b_alloc_q[j]     <= 1'b1;
          b_rec_q[j]       <= b_claim_rec[j];
          b_smem_sent_q[j] <= b_smem_grant_mask[j];
          b_smem_rcvd_q[j] <= 1'b0;
          b_sb_sent_q[j]   <= b_sb_grant_mask[j];
          b_sb_rcvd_q[j]   <= 4'h0;
        end else if (b_release[j]) begin
          b_alloc_q[j]     <= 1'b0;
          b_smem_sent_q[j] <= 1'b0;
          b_smem_rcvd_q[j] <= 1'b0;
          b_sb_sent_q[j]   <= 4'h0;
          b_sb_rcvd_q[j]   <= 4'h0;
        end else if (b_alloc_q[j]) begin
          b_smem_sent_q[j] <= b_smem_sent_q[j] | b_smem_grant_mask[j];
          b_smem_rcvd_q[j] <= b_smem_rcvd_q[j] | b_smem_rsp_mask[j];
          b_sb_sent_q[j]   <= b_sb_sent_q[j]   | b_sb_grant_mask[j];
          b_sb_rcvd_q[j]   <= b_sb_rcvd_q[j]   | b_sb_rsp_mask[j];
        end
      end

      // C read assembly FIFO
      if (c_push) begin
        c_tail_q <= c_tail_q + 2'd1;
      end
      if (c_pop) begin
        c_head_q <= c_head_q + 2'd1;
      end
      case ({c_push, c_pop})
        2'b10:   c_cnt_q <= c_cnt_q + 3'd1;
        2'b01:   c_cnt_q <= c_cnt_q - 3'd1;
        default: ;
      endcase

      for (int e = 0; e < C_FIFO_DEPTH; e++) begin
        if (c_push && (c_tail_q == 2'(e))) begin
          c_rec_q[e]   <= c_cand_rec;
          c_slice_q[e] <= c_cand_slice;
          c_dcol_q[e]  <= rec_i[c_cand_rec].d_tmem_col;
          c_sent_q[e]  <= c_grant_row_mask[e];
          c_rcvd_q[e]  <= 8'h00;
        end else if (c_pop && (c_head_q == 2'(e))) begin
          c_sent_q[e]  <= 8'h00;
          c_rcvd_q[e]  <= 8'h00;
        end else begin
          c_sent_q[e]  <= c_sent_q[e] | c_grant_row_mask[e];
          c_rcvd_q[e]  <= c_rcvd_q[e] | c_rsp_row_mask[e];
        end
      end
    end
  end

  // Unreset payload storage writes (single writer per element)
  always_ff @(posedge clk) begin
    if (rst_n) begin
      for (int s = 0; s < A_SLOTS; s++) begin
        for (int h = 0; h < 2; h++) begin
          for (int rl = 0; rl < 4; rl++) begin
            // Low 128 bits: SMEM A or TMEM A half 0
            if (a_smem_rsp_mask[s][h]) begin
              a_data_q[s][4*h + rl][127:0] <= smem_rsp_data[256*rl +: 128];
            end else if (a_tmem_rsp_mask[s][0][4*h + rl]) begin
              a_data_q[s][4*h + rl][127:0] <= a_tmem_rsp_wr_data[s][0][4*h + rl];
            end

            // High 128 bits: SMEM A or TMEM A half 1
            if (a_smem_rsp_mask[s][h]) begin
              a_data_q[s][4*h + rl][255:128] <= smem_rsp_data[(256*rl + 128) +: 128];
            end else if (a_tmem_rsp_mask[s][1][4*h + rl]) begin
              a_data_q[s][4*h + rl][255:128] <= a_tmem_rsp_wr_data[s][1][4*h + rl];
            end
          end
        end

        for (int r = 0; r < DOT_ROWS; r++) begin
          // MXFP4 A scales
          if (a_sa_rsp_mask[s][r]) begin
            a_scale_q[s][r] <= a_sa_rsp_wr_data[s][r];
          end
        end
      end

      for (int j = 0; j < B_SLOTS; j++) begin
        for (int c = 0; c < DOT_COLS; c++) begin
          if (b_smem_rsp_mask[j]) begin
            b_data_q[j][c] <= smem_rsp_data[256*c +: 256];
          end
          if (b_sb_rsp_mask[j][c]) begin
            b_scale_q[j][c] <= b_sb_rsp_wr_data[j][c];
          end
        end
      end

      for (int e = 0; e < C_FIFO_DEPTH; e++) begin
        for (int r = 0; r < DOT_ROWS; r++) begin
          if (c_rsp_row_mask[e][r]) begin
            c_data_q[e][r] <= c_rsp_wr_data[e][r];
          end
        end
      end
    end
  end

  logic _unused_ok;
  assign _unused_ok = &{
    1'b0,
    rec_i,
    exec_rec_desc,
    c_dcol_q,
    c_tgt_dcol[1:0],
    tmem_rsp_tag,
    smem_rsp_tag
  };

`ifndef SYNTHESIS
  initial begin
    assert (TC_RD_TAG_W == $bits(vbw_tc_rd_tag_t))
      else $fatal(1, "vbw_operand_buffers: TC_RD_TAG_W must equal $bits(vbw_tc_rd_tag_t)");
  end

  logic          assert_smem_held_q;
  logic [8:0]    assert_smem_line_q;
  vbw_smem_tag_t assert_smem_tag_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      assert_smem_held_q <= 1'b0;
      assert_smem_line_q <= 9'd0;
      assert_smem_tag_q  <= '0;
    end else begin
      if (assert_smem_held_q) begin
        assert (smem_req_valid)
          else $error("vbw_operand_buffers: smem_req_valid dropped while stalled");
        assert (smem_req_line == assert_smem_line_q)
          else $error("vbw_operand_buffers: smem_req_line changed while stalled");
        assert (smem_req_tag == assert_smem_tag_q)
          else $error("vbw_operand_buffers: smem_req_tag changed while stalled");
      end
      assert_smem_held_q <= smem_req_valid && !smem_req_ready;
      assert_smem_line_q <= smem_req_line;
      assert_smem_tag_q  <= smem_req_tag;
    end
  end

  always_ff @(posedge clk) begin
    if (rst_n) begin
      // Exactly one stall cause when exec_valid && !dot_issue_fire
      if (exec_valid_i && !dot_issue_fire_o) begin
        assert ((2'(stall_no_d_credit_o)
                 + 2'(stall_cross_cmd_dep_o)
                 + 2'(stall_missing_operand_o)) == 2'd1)
          else $error("vbw_operand_buffers: stall classification is not one-hot");
      end else begin
        assert (!stall_no_d_credit_o && !stall_cross_cmd_dep_o && !stall_missing_operand_o)
          else $error("vbw_operand_buffers: stall flag asserted outside stalled exec cycle");
      end

      // C FIFO invariants
      assert (c_cnt_q <= 3'd4)
        else $error("vbw_operand_buffers: c_cnt_q overflow");
      if (c_push && c_pop) begin
        assert (c_head_q != c_tail_q)
          else $error("vbw_operand_buffers: simultaneous C push and pop on same slot");
      end

      // Slot release and claim/return mutual exclusion
      assert (!(a_claim_valid[0] && a_claim_valid[1] && (a_claim_rec[0] == a_claim_rec[1])))
        else $error("vbw_operand_buffers: same record claimed both A slots simultaneously");
      for (int s = 0; s < A_SLOTS; s++) begin
        assert (!(a_claim_valid[s] && a_release[s]))
          else $error("vbw_operand_buffers: A slot %0d simultaneous claim and release", s);
        if (a_release[s]) begin
          assert ((a_smem_rsp_mask[s] == 2'b00)
                  && (a_tmem_rsp_mask[s] == '0)
                  && (a_sa_rsp_mask[s] == 8'h00))
            else $error("vbw_operand_buffers: response arrived on releasing A slot %0d", s);
        end
        if (a_claim_valid[s]) begin
          assert ((a_smem_rsp_mask[s] == 2'b00)
                  && (a_tmem_rsp_mask[s] == '0)
                  && (a_sa_rsp_mask[s] == 8'h00))
            else $error("vbw_operand_buffers: unsolicited response on free A slot %0d", s);
        end
      end

      for (int j = 0; j < B_SLOTS; j++) begin
        assert (!(b_claim_valid[j] && b_release[j]))
          else $error("vbw_operand_buffers: B slot %0d simultaneous claim and release", j);
        if (b_release[j]) begin
          assert (!b_smem_rsp_mask[j] && (b_sb_rsp_mask[j] == 4'h0))
            else $error("vbw_operand_buffers: response arrived on releasing B slot %0d", j);
        end
        if (b_claim_valid[j]) begin
          assert (!b_smem_rsp_mask[j] && (b_sb_rsp_mask[j] == 4'h0))
            else $error("vbw_operand_buffers: unsolicited response on free B slot %0d", j);
        end
      end

      // Per-bank TC read grant streams are pairwise disjoint
      for (int b = 0; b < TMEM_BANKS; b++) begin
        assert ((3'(tc_c_rd_grant_o[b])
                 + 3'(tc_a_rd_grant_o[b])
                 + 3'(tc_sa_rd_grant_o[b])
                 + 3'(tc_sb_rd_grant_o[b])) <= 3'd1)
          else $error("vbw_operand_buffers: multiple TC read streams granted bank %0d", b);

        // Returning TMEM read tags must match bank lane and owning record
        if (tc_rd_rsp_valid[b]) begin
          case (tmem_rsp_tag[b].kind)
            TC_RD_C: begin
              assert (tmem_rsp_tag[b].lane_idx == 3'(b))
                else $error("vbw_operand_buffers: TC_RD_C bank %0d lane mismatch", b);
              assert (tmem_rsp_tag[b].rec_id == c_rec_q[tmem_rsp_tag[b].slot_idx[1:0]])
                else $error("vbw_operand_buffers: TC_RD_C bank %0d rec_id mismatch", b);
            end
            TC_RD_A: begin
              assert (tmem_rsp_tag[b].lane_idx == 3'(b))
                else $error("vbw_operand_buffers: TC_RD_A bank %0d lane mismatch", b);
              assert (a_alloc_q[tmem_rsp_tag[b].slot_idx[0]]
                      && (tmem_rsp_tag[b].rec_id == a_rec_q[tmem_rsp_tag[b].slot_idx[0]]))
                else $error("vbw_operand_buffers: TC_RD_A bank %0d owner mismatch", b);
            end
            TC_RD_SA: begin
              assert (tmem_rsp_tag[b].lane_idx == 3'(b))
                else $error("vbw_operand_buffers: TC_RD_SA bank %0d lane mismatch", b);
              assert (a_alloc_q[tmem_rsp_tag[b].slot_idx[0]]
                      && (tmem_rsp_tag[b].rec_id == a_rec_q[tmem_rsp_tag[b].slot_idx[0]]))
                else $error("vbw_operand_buffers: TC_RD_SA bank %0d owner mismatch", b);
            end
            default: begin
              assert (tmem_rsp_tag[b].lane_idx == {1'b0, 2'(b)})
                else $error("vbw_operand_buffers: TC_RD_SB bank %0d lane mismatch", b);
              assert (b_alloc_q[tmem_rsp_tag[b].slot_idx]
                      && (tmem_rsp_tag[b].rec_id == b_rec_q[tmem_rsp_tag[b].slot_idx]))
                else $error("vbw_operand_buffers: TC_RD_SB bank %0d owner mismatch", b);
            end
          endcase
        end
      end

      if (smem_rsp_valid) begin
        if (!smem_rsp_tag.is_b) begin
          assert (a_alloc_q[smem_rsp_tag.slot_idx[0]]
                  && (smem_rsp_tag.rec_id == a_rec_q[smem_rsp_tag.slot_idx[0]]))
            else $error("vbw_operand_buffers: SMEM A response owner mismatch");
        end else begin
          assert (b_alloc_q[smem_rsp_tag.slot_idx]
                  && (smem_rsp_tag.rec_id == b_rec_q[smem_rsp_tag.slot_idx]))
            else $error("vbw_operand_buffers: SMEM B response owner mismatch");
        end
      end
    end
  end
`endif
endmodule

`default_nettype wire
