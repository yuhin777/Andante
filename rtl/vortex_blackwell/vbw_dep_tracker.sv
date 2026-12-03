// Per-slice older-D write acknowledgement prefix tracker and cross-command
// TMEM read dependency checker.
//
// In normal operation (ENABLE_TEST_STALLS == 0), D writes are granted strictly
// in slice order from the D FIFO head and L_ACK is fixed with ready-tied ACK
// sinks, so ACKs arrive in slice order; a 10-bit per-record counter suffices
// (acked_prefix = ack_cnt_q[r][9:3]). When ENABLE_TEST_STALLS == 1, per-bank
// ACK stall injection can reorder ACKs across banks, so a 64 x 8 bitmask and
// contiguous prefix scan track exact slice readiness and command completion.

`default_nettype none

module vbw_dep_tracker
  import vbw_pkg::*;
#(
  parameter int TC_WR_TAG_W        = $bits(vbw_tc_wr_tag_t),
  parameter bit ENABLE_TEST_STALLS = 1'b0
) (
  input  logic                                    clk,
  input  logic                                    rst_n,

  // Active command records from vbw_cmd_queue
  input  vbw_cmd_rec_t [NUM_RECORDS-1:0]          rec_i,
  input  logic                                    head_i,
  input  logic [1:0]                              count_i,
  input  logic                                    rec_accept_valid_i,
  input  logic                                    rec_accept_id_i,
  input  logic                                    rec_retire_valid_i,
  input  logic                                    rec_retire_id_i,

  // Per-bank TC write ACKs from vbw_tmem_partition
  input  logic [TMEM_BANKS-1:0]                   tc_wr_ack_valid_i,
  input  logic [TMEM_BANKS-1:0][TC_WR_TAG_W-1:0]  tc_wr_ack_tag_i,

  // Registered ACK completion status
  output logic [NUM_RECORDS-1:0][6:0]             acked_prefix_o,
  output logic [NUM_RECORDS-1:0]                  acks_done_o,

  // Combinational prefetch dependency queries
  input  logic                                    q_c_rec_i,
  input  logic [5:0]                              q_c_slice_i,
  output logic                                    q_c_dep_ok_o,

  input  logic [A_SLOTS-1:0]                      q_a_rec_i,
  input  logic [A_SLOTS-1:0][1:0]                 q_a_rg_i,
  output logic [A_SLOTS-1:0]                      q_a_h0_dep_ok_o,
  output logic [A_SLOTS-1:0]                      q_a_h1_dep_ok_o,

  input  logic [A_SLOTS-1:0]                      q_sa_rec_i,
  output logic [A_SLOTS-1:0]                      q_sa_dep_ok_o,

  output logic [NUM_RECORDS-1:0][1:0]             sb_half_dep_ok_o,

  // Combinational current-executing-slice dependency queries (for stall counters)
  input  logic                                    exec_rec_i,
  input  logic [5:0]                              exec_slice_i,
  output logic                                    exec_c_dep_ok_o,
  output logic                                    exec_a_h0_dep_ok_o,
  output logic                                    exec_a_h1_dep_ok_o,
  output logic                                    exec_sa_dep_ok_o,
  output logic                                    exec_sb_dep_ok_o
);
  logic [NUM_RECORDS-1:0][6:0] acked_prefix_w;

  logic [SLICES_PER_CMD-1:0] older_slice_done;

  // Aligned 8x4 block (old C slice or TMEM A half) overlap check against older D
  function automatic logic block_dep_ok(
    input logic       older_legal,
    input logic       older_id,
    input logic [8:0] d_old,
    input logic [6:0] acked_old,
    input logic       q_rec,
    input logic [1:0] q_rg,
    input logic [9:0] block_col10
  );
    logic [9:0] d_old10;
    logic [9:0] d_old_end10;
    logic [9:0] diff10;
    logic [5:0] k_slice;
    logic       overlaps;
    logic       _unused_fn;

    d_old10     = {1'b0, d_old};
    d_old_end10 = d_old10 + 10'd64;
    overlaps    = (block_col10 >= d_old10) && (block_col10 < d_old_end10);
    diff10      = block_col10 - d_old10;
    k_slice     = {q_rg, diff10[5:2]};
    _unused_fn  = &{1'b0, diff10[9:6], diff10[1:0]};

    if (!(older_legal && (q_rec != older_id))) begin
      return 1'b1;
    end else if (!overlaps) begin
      return 1'b1;
    end else if (ENABLE_TEST_STALLS) begin
      return older_slice_done[k_slice];
    end else begin
      return (acked_old > {1'b0, k_slice});
    end
  endfunction

  // Conservative full-drain overlap check for younger MXFP4 scales against older D
  function automatic logic scale_dep_ok(
    input logic       older_legal,
    input logic       older_id,
    input logic [8:0] d_old,
    input logic [6:0] acked_old,
    input logic       q_rec,
    input logic [9:0] scale_col10
  );
    logic [9:0] d_old10;
    logic [9:0] d_old_end10;
    logic       overlaps;

    d_old10     = {1'b0, d_old};
    d_old_end10 = d_old10 + 10'd64;
    overlaps    = (scale_col10 >= d_old10) && (scale_col10 < d_old_end10);

    if (!(older_legal && (q_rec != older_id))) begin
      return 1'b1;
    end else if (!overlaps) begin
      return 1'b1;
    end else begin
      return (acked_old == 7'd64);
    end
  endfunction

  if (ENABLE_TEST_STALLS) begin : gen_mask_tracker
    logic [NUM_RECORDS-1:0][SLICES_PER_CMD-1:0][DOT_ROWS-1:0] ack_mask_q, ack_mask_d;
    logic [NUM_RECORDS-1:0][6:0]                              acked_prefix_q, acked_prefix_d;

    always_comb begin
      vbw_tc_wr_tag_t ack_tag;
      logic           found_gap;

      ack_tag        = '0;
      found_gap      = 1'b0;
      ack_mask_d     = ack_mask_q;
      acked_prefix_d = acked_prefix_q;

      if (rec_retire_valid_i) begin
        ack_mask_d[rec_retire_id_i] = '0;
      end
      if (rec_accept_valid_i) begin
        ack_mask_d[rec_accept_id_i] = '0;
      end

      for (int b = 0; b < TMEM_BANKS; b++) begin
        if (tc_wr_ack_valid_i[b]) begin
          ack_tag = vbw_tc_wr_tag_t'(tc_wr_ack_tag_i[b][$bits(vbw_tc_wr_tag_t)-1:0]);
          ack_mask_d[ack_tag.rec_id][ack_tag.slice_idx][ack_tag.row_in_grp] = 1'b1;
        end
      end

      for (int r = 0; r < NUM_RECORDS; r++) begin
        found_gap         = 1'b0;
        acked_prefix_d[r] = 7'd64;
        for (int s = 0; s < SLICES_PER_CMD; s++) begin
          if (!found_gap && !(&ack_mask_d[r][s])) begin
            acked_prefix_d[r] = 7'(s);
            found_gap         = 1'b1;
          end
        end
      end
    end

    always_ff @(posedge clk) begin
      if (!rst_n) begin
        ack_mask_q     <= '0;
        acked_prefix_q <= '0;
      end else begin
        ack_mask_q     <= ack_mask_d;
        acked_prefix_q <= acked_prefix_d;
      end
    end

    for (genvar s = 0; s < SLICES_PER_CMD; s++) begin : gen_slice_done
      assign older_slice_done[s] = &ack_mask_q[head_i][s];
    end
    assign acked_prefix_w = acked_prefix_q;

`ifndef SYNTHESIS
    always_ff @(posedge clk) begin
      if (rst_n) begin
        for (int b = 0; b < TMEM_BANKS; b++) begin
          if (tc_wr_ack_valid_i[b]) begin
            vbw_tc_wr_tag_t t;
            t = vbw_tc_wr_tag_t'(tc_wr_ack_tag_i[b][$bits(vbw_tc_wr_tag_t)-1:0]);
            assert (!ack_mask_q[t.rec_id][t.slice_idx][t.row_in_grp])
              else $error("vbw_dep_tracker: duplicate ACK rec=%0d slice=%0d row=%0d",
                          t.rec_id, t.slice_idx, t.row_in_grp);
          end
        end
      end
    end
`endif
  end else begin : gen_cnt_tracker
    assign older_slice_done = '0;
    // Production path: fixed L_ACK + head-only writeback guarantees ACKs arrive
    // strictly in slice order, so a 10-bit counter per record replaces the
    // 1024-bit mask and 64-deep prefix scan with identical e+1 timing.
    logic [NUM_RECORDS-1:0][9:0] ack_cnt_q, ack_cnt_d;

    always_comb begin
      vbw_tc_wr_tag_t              ack_tag;
      logic [NUM_RECORDS-1:0][4:0] rec_ack_inc;
      logic                        _unused_ack_tag;

      ack_tag         = '0;
      rec_ack_inc     = '0;
      ack_cnt_d       = ack_cnt_q;
      _unused_ack_tag = 1'b0;

      if (rec_retire_valid_i) begin
        ack_cnt_d[rec_retire_id_i] = 10'd0;
      end
      if (rec_accept_valid_i) begin
        ack_cnt_d[rec_accept_id_i] = 10'd0;
      end

      for (int b = 0; b < TMEM_BANKS; b++) begin
        if (tc_wr_ack_valid_i[b]) begin
          ack_tag = vbw_tc_wr_tag_t'(tc_wr_ack_tag_i[b][$bits(vbw_tc_wr_tag_t)-1:0]);
          rec_ack_inc[ack_tag.rec_id] = rec_ack_inc[ack_tag.rec_id] + 5'd1;
          _unused_ack_tag |= &{1'b0, ack_tag};
        end
      end

      for (int r = 0; r < NUM_RECORDS; r++) begin
        ack_cnt_d[r] = ack_cnt_d[r] + {5'd0, rec_ack_inc[r]};
      end
    end

    always_ff @(posedge clk) begin
      if (!rst_n) begin
        ack_cnt_q <= '0;
      end else begin
        ack_cnt_q <= ack_cnt_d;
      end
    end

    for (genvar gr = 0; gr < NUM_RECORDS; gr++) begin : gen_prefix
      assign acked_prefix_w[gr] = ack_cnt_q[gr][9:3];
    end

`ifndef SYNTHESIS
    logic [NUM_RECORDS-1:0][SLICES_PER_CMD-1:0][DOT_ROWS-1:0] assert_ack_mask_q;

    always_ff @(posedge clk) begin
      if (!rst_n) begin
        assert_ack_mask_q <= '0;
      end else begin
        if (rec_retire_valid_i) begin
          assert_ack_mask_q[rec_retire_id_i] <= '0;
        end
        if (rec_accept_valid_i) begin
          assert_ack_mask_q[rec_accept_id_i] <= '0;
        end
        for (int r = 0; r < NUM_RECORDS; r++) begin
          assert (ack_cnt_q[r] <= 10'd512)
            else $error("vbw_dep_tracker: ack_cnt_q[%0d]=%0d overflow", r, ack_cnt_q[r]);
        end
        for (int b = 0; b < TMEM_BANKS; b++) begin
          if (tc_wr_ack_valid_i[b]) begin
            vbw_tc_wr_tag_t t;
            t = vbw_tc_wr_tag_t'(tc_wr_ack_tag_i[b][$bits(vbw_tc_wr_tag_t)-1:0]);
            assert (!assert_ack_mask_q[t.rec_id][t.slice_idx][t.row_in_grp])
              else $error("vbw_dep_tracker: duplicate ACK rec=%0d slice=%0d row=%0d",
                          t.rec_id, t.slice_idx, t.row_in_grp);
            assert ((ack_cnt_q[t.rec_id] < 10'd512)
                    && (t.slice_idx == ack_cnt_q[t.rec_id][8:3]))
              else $error("vbw_dep_tracker: out-of-order ACK rec=%0d slice=%0d expected=%0d",
                          t.rec_id, t.slice_idx, ack_cnt_q[t.rec_id][8:3]);
            assert_ack_mask_q[t.rec_id][t.slice_idx][t.row_in_grp] <= 1'b1;
          end
        end
      end
    end
`endif
  end

  assign acked_prefix_o = acked_prefix_w;
  for (genvar gr = 0; gr < NUM_RECORDS; gr++) begin : gen_acks_done
    assign acks_done_o[gr] = (acked_prefix_w[gr] == 7'd64);
  end

  // Combinational hazard queries use only registered ACK state.
  logic       older_legal;
  logic [8:0] d_old;
  logic [6:0] acked_old;

  assign older_legal = (count_i == 2'd2) && rec_i[head_i].valid && !rec_i[head_i].is_malformed;
  assign d_old       = rec_i[head_i].d_tmem_col;
  assign acked_old   = acked_prefix_w[head_i];

  always_comb begin
    for (int r = 0; r < NUM_RECORDS; r++) begin
      sb_half_dep_ok_o[r][0] = scale_dep_ok(
        older_legal, head_i, d_old, acked_old,
        1'(r), {1'b0, rec_i[r].scale_b_col}
      );
      sb_half_dep_ok_o[r][1] = scale_dep_ok(
        older_legal, head_i, d_old, acked_old,
        1'(r), {1'b0, rec_i[r].scale_b_col} + 10'd1
      );
    end
  end

  always_comb begin
    logic [9:0] c_col10;

    c_col10      = {1'b0, rec_i[q_c_rec_i].d_tmem_col} + {4'd0, q_c_slice_i[3:0], 2'b00};
    q_c_dep_ok_o = block_dep_ok(
      older_legal, head_i, d_old, acked_old,
      q_c_rec_i, q_c_slice_i[5:4], c_col10
    );
  end

  always_comb begin
    logic [9:0] a_col0_10;
    logic [9:0] a_col1_10;

    a_col0_10 = '0;
    a_col1_10 = '0;
    for (int s = 0; s < A_SLOTS; s++) begin
      a_col0_10          = {1'b0, rec_i[q_a_rec_i[s]].a_tmem_col};
      a_col1_10          = a_col0_10 + 10'd4;
      q_a_h0_dep_ok_o[s] = block_dep_ok(
        older_legal, head_i, d_old, acked_old,
        q_a_rec_i[s], q_a_rg_i[s], a_col0_10
      );
      q_a_h1_dep_ok_o[s] = block_dep_ok(
        older_legal, head_i, d_old, acked_old,
        q_a_rec_i[s], q_a_rg_i[s], a_col1_10
      );
    end
  end

  always_comb begin
    logic [9:0] sa_col10;

    sa_col10 = '0;
    for (int s = 0; s < A_SLOTS; s++) begin
      sa_col10         = {1'b0, rec_i[q_sa_rec_i[s]].scale_a_col};
      q_sa_dep_ok_o[s] = scale_dep_ok(
        older_legal, head_i, d_old, acked_old,
        q_sa_rec_i[s], sa_col10
      );
    end
  end

  always_comb begin
    logic [9:0] ex_c_col10;
    logic [9:0] ex_a0_col10;
    logic [9:0] ex_a1_col10;
    logic [9:0] ex_sa_col10;
    logic [9:0] ex_sb_col10;

    ex_c_col10         = {1'b0, rec_i[exec_rec_i].d_tmem_col} + {4'd0, exec_slice_i[3:0], 2'b00};
    ex_a0_col10        = {1'b0, rec_i[exec_rec_i].a_tmem_col};
    ex_a1_col10        = ex_a0_col10 + 10'd4;
    ex_sa_col10        = {1'b0, rec_i[exec_rec_i].scale_a_col};
    ex_sb_col10        = {1'b0, rec_i[exec_rec_i].scale_b_col} + {9'd0, exec_slice_i[3]};

    exec_c_dep_ok_o    = block_dep_ok(
      older_legal, head_i, d_old, acked_old,
      exec_rec_i, exec_slice_i[5:4], ex_c_col10
    );
    exec_a_h0_dep_ok_o = block_dep_ok(
      older_legal, head_i, d_old, acked_old,
      exec_rec_i, exec_slice_i[5:4], ex_a0_col10
    );
    exec_a_h1_dep_ok_o = block_dep_ok(
      older_legal, head_i, d_old, acked_old,
      exec_rec_i, exec_slice_i[5:4], ex_a1_col10
    );
    exec_sa_dep_ok_o   = scale_dep_ok(
      older_legal, head_i, d_old, acked_old,
      exec_rec_i, ex_sa_col10
    );
    exec_sb_dep_ok_o   = scale_dep_ok(
      older_legal, head_i, d_old, acked_old,
      exec_rec_i, ex_sb_col10
    );
  end

  logic _unused_ok;
  assign _unused_ok = &{1'b0, rec_i, tc_wr_ack_tag_i};

`ifndef SYNTHESIS
  initial begin
    assert (TC_WR_TAG_W == $bits(vbw_tc_wr_tag_t))
      else $fatal(1, "vbw_dep_tracker: TC_WR_TAG_W must equal $bits(vbw_tc_wr_tag_t)");
  end

  vbw_tc_wr_tag_t [TMEM_BANKS-1:0] assert_ack_tag;

  always_comb begin
    for (int b = 0; b < TMEM_BANKS; b++) begin
      assert_ack_tag[b] = vbw_tc_wr_tag_t'(tc_wr_ack_tag_i[b][$bits(vbw_tc_wr_tag_t)-1:0]);
    end
  end

  always_ff @(posedge clk) begin
    if (rst_n) begin
      for (int b = 0; b < TMEM_BANKS; b++) begin
        if (tc_wr_ack_valid_i[b]) begin
          assert (rec_i[assert_ack_tag[b].rec_id].valid
                  && !rec_i[assert_ack_tag[b].rec_id].is_malformed)
            else $error("vbw_dep_tracker: ACK arrived for invalid or malformed record %0d",
                        assert_ack_tag[b].rec_id);
          assert (assert_ack_tag[b].row_in_grp == 3'(b))
            else $error("vbw_dep_tracker: bank %0d ACK row_in_grp=%0d mismatch",
                        b, assert_ack_tag[b].row_in_grp);
        end
      end
    end
  end
`endif
endmodule

`default_nettype wire
