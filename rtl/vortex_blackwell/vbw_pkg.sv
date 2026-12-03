// Package of architectural constants, TMEM mapping helpers, descriptor legality
// checks, and shared packet types for the Vortex Blackwell-style Tensor Core.

package vbw_pkg;
  // Architectural geometry and storage capacities
  localparam int TMEM_ROWS          = 32;
  localparam int TMEM_COLS          = 512;
  localparam int TMEM_GROUPS        = 2;
  localparam int TMEM_BANKS_PER_GRP = 8;
  localparam int TMEM_BANKS         = TMEM_GROUPS * TMEM_BANKS_PER_GRP;
  localparam int TMEM_DEPTH         = 256;
  localparam int TMEM_ADDR_W        = 8;
  localparam int TMEM_WORD_W        = 128;
  localparam int TMEM_CELL_W        = 32;

  localparam int DOT_ROWS           = 8;
  localparam int DOT_COLS           = 4;
  localparam int DOT_LANES          = 32;
  localparam int DOT_STAGES         = 5;

  localparam int NUM_RECORDS        = 2;
  localparam int ROW_GROUPS         = 4;
  localparam int COL_GROUPS         = 16;
  localparam int SLICES_PER_CMD     = ROW_GROUPS * COL_GROUPS;

  localparam int A_SLOTS            = 2;
  localparam int B_SLOTS            = COL_GROUPS;
  localparam int C_FIFO_DEPTH       = 4;
  localparam int D_FIFO_DEPTH       = 8;

  localparam int DEFAULT_L_ACK      = 3;
  localparam logic [31:0] INVALID_U32 = 32'hFFFF_FFFF;

  // Pure TMEM physical address mapping (proposal.md Section 1)
  function automatic logic tmem_bank_group(
    input logic [4:0] row,
    input logic [8:0] col
  );
    logic _unused_ok;
    _unused_ok = &{1'b0, row[4], row[2:0], col[8:3], col[1:0]};
    return col[2] ^ row[3];
  endfunction

  function automatic logic [3:0] tmem_phys_bank(
    input logic [4:0] row,
    input logic [8:0] col
  );
    logic _unused_ok;
    _unused_ok = &{1'b0, row[4], col[8:3], col[1:0]};
    return {col[2] ^ row[3], row[2:0]};
  endfunction

  function automatic logic [7:0] tmem_word_addr(
    input logic [4:0] row,
    input logic [8:0] col
  );
    logic _unused_ok;
    _unused_ok = &{1'b0, row[2:0], col[2:0]};
    return {row[4:3], col[8:3]};
  endfunction

  function automatic logic [1:0] tmem_cell_idx(
    input logic [8:0] col
  );
    logic _unused_ok;
    _unused_ok = &{1'b0, col[8:2]};
    return col[1:0];
  endfunction

  // Pure MMA descriptor legality check with 33-bit unsigned range sums
  // evaluated before any address truncation.
  function automatic logic vbw_desc_legal(
    input logic        tmask0,
    input logic [31:0] a,
    input logic [31:0] b,
    input logic [31:0] d,
    input logic [31:0] flags,
    input logic [31:0] scale_a,
    input logic [31:0] scale_b,
    input logic [31:0] rs2_reserved,
    input logic [31:0] local_mem_limit
  );
    logic        is_fp4;
    logic        a_from_tmem;
    logic [32:0] smem_limit_ext;
    logic [32:0] a_ext;
    logic [32:0] b_ext;
    logic [32:0] d_ext;
    logic [32:0] d_end;
    logic [32:0] sa_ext;
    logic [32:0] sb_ext;
    logic        ok;
    logic        _unused_ok;

    is_fp4         = flags[0];
    a_from_tmem    = flags[4];
    smem_limit_ext = {1'b0, local_mem_limit};
    a_ext          = {1'b0, a};
    b_ext          = {1'b0, b};
    d_ext          = {1'b0, d};
    d_end          = d_ext + 33'd64;
    sa_ext         = {1'b0, scale_a};
    sb_ext         = {1'b0, scale_b};
    _unused_ok     = &{1'b0, flags[1]};

    ok = 1'b1;

    // Lane 0 active, reserved fields zero, N=64 code (flags[3:2] == 2'b00)
    if (!tmask0) ok = 1'b0;
    if (rs2_reserved != 32'd0) ok = 1'b0;
    if (flags[31:5] != 27'd0) ok = 1'b0;
    if (flags[3:2] != 2'b00) ok = 1'b0;

    // SMEM B: 128-byte aligned, fits in local_mem_limit and 64 KiB descriptor space
    if (b[6:0] != 7'd0) ok = 1'b0;
    if ((b_ext + 33'd2048) > smem_limit_ext) ok = 1'b0;
    if ((b_ext + 33'd2048) > 33'd65536) ok = 1'b0;

    // A operand: SMEM A or TMEM A
    if (!a_from_tmem) begin
      if (a[6:0] != 7'd0) ok = 1'b0;
      if ((a_ext + 33'd1024) > smem_limit_ext) ok = 1'b0;
      if ((a_ext + 33'd1024) > 33'd65536) ok = 1'b0;
    end else begin
      if (a[1:0] != 2'd0) ok = 1'b0;
      if ((a_ext + 33'd8) > 33'(TMEM_COLS)) ok = 1'b0;
      // Reject intra-command D overlap with TMEM A: [a, a+8) vs [d, d+64)
      if ((a_ext < d_end) && (d_ext < (a_ext + 33'd8))) ok = 1'b0;
    end

    // D operand: 4-column aligned, [d, d+64) within TMEM_COLS columns
    if (d[1:0] != 2'd0) ok = 1'b0;
    if (d_end > 33'(TMEM_COLS)) ok = 1'b0;

    // MXFP4 scales (BF16 ignores scale_a and scale_b)
    if (is_fp4) begin
      if ((sa_ext + 33'd1) > 33'(TMEM_COLS)) ok = 1'b0;
      if ((sb_ext + 33'd2) > 33'(TMEM_COLS)) ok = 1'b0;
      // Reject intra-command D overlap with scale_a [sa, sa+1) or scale_b [sb, sb+2)
      if ((sa_ext >= d_ext) && (sa_ext < d_end)) ok = 1'b0;
      if ((sb_ext < d_end) && (d_ext < (sb_ext + 33'd2))) ok = 1'b0;
    end

    return ok;
  endfunction

  // Packed command, pipeline, and memory transaction descriptors
  typedef struct packed {
    logic       valid;
    logic       is_malformed;
    logic       is_fp4;
    logic       acc_en;
    logic       a_from_tmem;
    logic [8:0] a_smem_line;
    logic [8:0] b_smem_line;
    logic [8:0] a_tmem_col;
    logic [8:0] d_tmem_col;
    logic [8:0] scale_a_col;
    logic [8:0] scale_b_col;
  } vbw_cmd_rec_t;

  typedef struct packed {
    logic       rec_id;
    logic [5:0] slice_idx;
    logic [8:0] d_base_col;
  } vbw_slice_tag_t;

  typedef struct packed {
    logic       rec_id;
    logic       is_b;
    logic [3:0] slot_idx;
    logic       a_half;
  } vbw_smem_tag_t;

  typedef enum logic [1:0] {
    TC_RD_C  = 2'd0,
    TC_RD_A  = 2'd1,
    TC_RD_SA = 2'd2,
    TC_RD_SB = 2'd3
  } vbw_tc_rd_kind_e;

  typedef struct packed {
    vbw_tc_rd_kind_e kind;
    logic            rec_id;
    logic [3:0]      slot_idx;
    logic            half_idx;
    logic [1:0]      cell_idx;
    logic [2:0]      lane_idx;
  } vbw_tc_rd_tag_t;

  typedef struct packed {
    logic       rec_id;
    logic [5:0] slice_idx;
    logic [2:0] row_in_grp;
  } vbw_tc_wr_tag_t;

  typedef struct packed {
    logic [31:0] tmem_rd_grants_c;
    logic [31:0] tmem_rd_grants_a;
    logic [31:0] tmem_rd_grants_sa;
    logic [31:0] tmem_rd_grants_sb;
    logic [31:0] tmem_rd_grants_win;
    logic [31:0] tmem_wr_grants_d;
    logic [31:0] tmem_wr_grants_win;
    logic [31:0] tmem_rw_same_word_defers;
    logic [31:0] smem_rd_grants_a;
    logic [31:0] smem_rd_grants_b;
    logic [31:0] dot_issue_beats;
    logic [31:0] active_cycles;
    logic [31:0] no_issue_cycles;
    logic [31:0] stall_missing_operand;
    logic [31:0] stall_cross_cmd_dep;
    logic [31:0] stall_no_d_credit;
  } vbw_perf_t;

  typedef struct packed {
    logic          legal_mma_live; // A legal record is resident before the sampling edge.
    logic          dot_issue_valid;
    logic          dot_issue_rec;
    logic [5:0]    dot_issue_slice;
    logic          d_enq_valid;
    logic          d_enq_rec;
    logic [5:0]    d_enq_slice;
    logic [15:0]   d_wr_grant_mask;
    logic [15:0]   d_wr_ack_mask;
    logic [15:0]   tc_c_rd_grant_mask;
    logic [15:0]   tc_a_rd_grant_mask;
    logic [15:0]   tc_sa_rd_grant_mask;
    logic [15:0]   tc_sb_rd_grant_mask;
    logic [15:0]   win_rd_grant_mask;
    logic [15:0]   win_wr_grant_mask;
    logic [15:0]   tmem_rd_grant_mask;
    logic [15:0]   tmem_wr_grant_mask;
    logic [15:0]   tmem_same_word_defer_mask;
    logic          smem_req_fire;
    vbw_smem_tag_t smem_req_tag;
    logic          smem_rsp_fire;
    vbw_smem_tag_t smem_rsp_tag;
    logic          bar_ev_fire;
    logic          bar_ev_rec;
  } vbw_trace_t;
endpackage
