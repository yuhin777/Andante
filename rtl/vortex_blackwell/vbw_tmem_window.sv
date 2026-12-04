// 32-row x 16-column TMEM register-window load/store engine.
// All warps address the same 32 rows (row = lane 0..31). Supports arbitrary
// unaligned base columns (base + 16 <= 512) using cell_en[3:0] partial writes,
// preserves all 32 bits per cell, and completes stores only after every
// bank write acknowledgement has arrived.

`default_nettype none

module vbw_tmem_window
  import vbw_pkg::*;
#(
  parameter int WIN_RD_TAG_W = 6,
  parameter int WIN_WR_TAG_W = 2
) (
  input  logic                                    clk,
  input  logic                                    rst_n,

  // Launch interface
  input  logic                                    req_valid,
  output logic                                    req_ready,
  input  logic                                    req_is_store,
  input  logic [31:0]                             req_tmask,
  input  logic [31:0]                             req_base,
  input  logic                                    req_base_uniform,

  // Store beat stream in (16 beats x 32 lanes x 32 bits)
  input  logic                                    st_beat_valid,
  output logic                                    st_beat_ready,
  input  logic [TMEM_ROWS-1:0][TMEM_CELL_W-1:0]   st_beat_data,

  // Store completion status out
  output logic                                    st_done_valid,
  input  logic                                    st_done_ready,
  output logic [31:0]                             st_done_status,

  // Load beat stream out (16 beats x 32 lanes x 32 bits)
  output logic                                    ld_beat_valid,
  input  logic                                    ld_beat_ready,
  output logic [TMEM_ROWS-1:0][TMEM_CELL_W-1:0]   ld_beat_data,

  output logic                                    busy_o,

  // Per-bank TMEM read/write interface matching vbw_tmem_partition window slice
  output logic [TMEM_BANKS-1:0]                   rd_req_valid,
  input  logic [TMEM_BANKS-1:0]                   rd_req_ready,
  output logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0]  rd_req_addr,
  output logic [TMEM_BANKS-1:0][WIN_RD_TAG_W-1:0] rd_req_tag,
  input  logic [TMEM_BANKS-1:0]                   rd_rsp_valid,
  output logic [TMEM_BANKS-1:0]                   rd_rsp_ready,
  input  logic [TMEM_BANKS-1:0][TMEM_WORD_W-1:0]  rd_rsp_data,
  input  logic [TMEM_BANKS-1:0][WIN_RD_TAG_W-1:0] rd_rsp_tag,

  output logic [TMEM_BANKS-1:0]                   wr_req_valid,
  input  logic [TMEM_BANKS-1:0]                   wr_req_ready,
  output logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0]  wr_req_addr,
  output logic [TMEM_BANKS-1:0][TMEM_WORD_W-1:0]  wr_req_data,
  output logic [TMEM_BANKS-1:0][3:0]              wr_req_cell_en,
  output logic [TMEM_BANKS-1:0][WIN_WR_TAG_W-1:0] wr_req_tag,
  input  logic [TMEM_BANKS-1:0]                   wr_ack_valid,
  output logic [TMEM_BANKS-1:0]                   wr_ack_ready,
  input  logic [TMEM_BANKS-1:0][WIN_WR_TAG_W-1:0] wr_ack_tag
);
  typedef enum logic [3:0] {
    ST_IDLE         = 4'd0,
    ST_ILL_ST_DRAIN = 4'd1,
    ST_ILL_LD_EMIT  = 4'd2,
    ST_ST_COLLECT   = 4'd3,
    ST_ST_ISSUE     = 4'd4,
    ST_ST_WAIT_ACK  = 4'd5,
    ST_DONE         = 4'd6,
    ST_LD_HALF      = 4'd7,
    ST_LD_EMIT      = 4'd8
  } state_e;

  state_e state_q, state_d;

  logic        legal_q, legal_d;
  logic [31:0] tmask_q, tmask_d;
  logic [6:0]  base_wcol_q, base_wcol_d;
  logic [1:0]  base_off_q, base_off_d;
  logic [2:0]  last_blk_q, last_blk_d;
  logic [2:0]  blk_q, blk_d;
  logic        half_q, half_d;
  logic [1:0]  cell_q, cell_d;
  logic [3:0]  beat_cnt_q, beat_cnt_d;
  logic [3:0]  blk_cell_en_q, blk_cell_en_d;
  logic [15:0] pending_mask_q, pending_mask_d;
  logic [15:0] rsp_pending_mask_q, rsp_pending_mask_d;
  logic [7:0]  pending_acks_q, pending_acks_d;

  // 32 rows x 4 cells x 32-bit staging buffer
  logic [TMEM_ROWS-1:0][3:0][TMEM_CELL_W-1:0] stage_buf_q;

  // Request legality check (33-bit unsigned bound check before truncation)
  logic req_legal;
  assign req_legal = (&req_tmask)
                     && req_base_uniform
                     && (({1'b0, req_base} + 33'd16) <= 33'(TMEM_COLS));

  // Derived block coordinates
  logic [6:0] cur_wcol;
  logic [1:0] blk_last_cell;
  assign cur_wcol      = base_wcol_q + {4'd0, blk_q};
  assign blk_last_cell = (blk_q == 3'd4) ? (base_off_q - 2'd1) : 2'd3;

  // Constant response ready and busy flag
  assign rd_rsp_ready = 16'hFFFF;
  assign wr_ack_ready = 16'hFFFF;
  assign busy_o       = (state_q != ST_IDLE);

  // ---------------------------------------------------------------------------
  // Stage 1 (pure Moore outputs): depends solely on registered state (*_q)
  // ---------------------------------------------------------------------------
  always_comb begin
    logic [3:0] b4;
    logic [4:0] row_b;

    b4             = '0;
    row_b          = '0;

    req_ready      = 1'b0;
    st_beat_ready  = 1'b0;
    st_done_valid  = 1'b0;
    st_done_status = 32'd0;
    ld_beat_valid  = 1'b0;
    ld_beat_data   = '0;

    rd_req_valid   = '0;
    rd_req_addr    = '0;
    rd_req_tag     = '0;
    wr_req_valid   = '0;
    wr_req_addr    = '0;
    wr_req_data    = '0;
    wr_req_cell_en = '0;
    wr_req_tag     = '0;

    case (state_q)
      ST_IDLE: begin
        req_ready = 1'b1;
      end

      ST_ILL_ST_DRAIN: begin
        st_beat_ready = 1'b1;
      end

      ST_ILL_LD_EMIT: begin
        ld_beat_valid = 1'b1;
        for (int r = 0; r < TMEM_ROWS; r++) begin
          ld_beat_data[r] = tmask_q[r] ? INVALID_U32 : 32'd0;
        end
      end

      ST_ST_COLLECT: begin
        st_beat_ready = 1'b1;
      end

      ST_ST_ISSUE: begin
        for (int b = 0; b < TMEM_BANKS; b++) begin
          b4                = 4'(b);
          row_b             = {half_q, b4[3] ^ cur_wcol[0], b4[2:0]};
          wr_req_valid[b]   = pending_mask_q[b];
          wr_req_addr[b]    = {half_q, b4[3] ^ cur_wcol[0], cur_wcol[6:1]};
          wr_req_data[b]    = {
            stage_buf_q[row_b][3],
            stage_buf_q[row_b][2],
            stage_buf_q[row_b][1],
            stage_buf_q[row_b][0]
          };
          wr_req_cell_en[b] = blk_cell_en_q;
          wr_req_tag[b]     = WIN_WR_TAG_W'({blk_q[0], half_q});
        end
      end

      ST_ST_WAIT_ACK: begin
        // Wait for remaining bank write ACKs
      end

      ST_DONE: begin
        st_done_valid  = 1'b1;
        st_done_status = legal_q ? 32'd0 : INVALID_U32;
      end

      ST_LD_HALF: begin
        for (int b = 0; b < TMEM_BANKS; b++) begin
          b4              = 4'(b);
          row_b           = {half_q, b4[3] ^ cur_wcol[0], b4[2:0]};
          rd_req_valid[b] = pending_mask_q[b];
          rd_req_addr[b]  = {half_q, b4[3] ^ cur_wcol[0], cur_wcol[6:1]};
          rd_req_tag[b]   = WIN_RD_TAG_W'({blk_q[0], row_b});
        end
      end

      ST_LD_EMIT: begin
        ld_beat_valid = 1'b1;
        for (int r = 0; r < TMEM_ROWS; r++) begin
          ld_beat_data[r] = stage_buf_q[r][cell_q];
        end
      end

      default: begin
        // Keep safe defaults
      end
    endcase
  end

  // ---------------------------------------------------------------------------
  // Stage 2: Handshake masks, popcounts, and per-row read-response demux
  // ---------------------------------------------------------------------------
  logic        st_beat_fire;
  logic        ld_beat_fire;
  logic [15:0] rd_grant_mask;
  logic [15:0] rd_rsp_mask;
  logic [15:0] wr_grant_mask;
  logic [15:0] wr_ack_mask;
  logic [4:0]  wr_grant_cnt;
  logic [4:0]  wr_ack_cnt;

  assign st_beat_fire  = st_beat_valid && st_beat_ready;
  assign ld_beat_fire  = ld_beat_valid && ld_beat_ready;
  assign rd_grant_mask = rd_req_valid & rd_req_ready;
  assign rd_rsp_mask   = rd_rsp_valid & rd_rsp_ready;
  assign wr_grant_mask = wr_req_valid & wr_req_ready;
  assign wr_ack_mask   = wr_ack_valid & wr_ack_ready;

  logic [TMEM_ROWS-1:0]                  rd_rsp_row_valid;
  logic [TMEM_ROWS-1:0][TMEM_WORD_W-1:0] rd_rsp_row_data;

  always_comb begin
    logic [4:0] r5;
    logic [3:0] b_lo;
    logic [3:0] b_hi;
    logic [3:0] b_sel;

    r5    = '0;
    b_lo  = '0;
    b_hi  = '0;
    b_sel = '0;

    for (int r = 0; r < TMEM_ROWS; r++) begin
      r5    = 5'(r);
      b_lo  = {r5[3], r5[2:0]};
      b_hi  = {~r5[3], r5[2:0]};
      b_sel = cur_wcol[0] ? b_hi : b_lo;

      rd_rsp_row_valid[r] = (state_q == ST_LD_HALF) && (r5[4] == half_q) && rd_rsp_mask[b_sel];
      rd_rsp_row_data[r]  = rd_rsp_data[b_sel];
    end
  end

  always_comb begin
    wr_grant_cnt = 5'd0;
    wr_ack_cnt   = 5'd0;
    for (int b = 0; b < TMEM_BANKS; b++) begin
      wr_grant_cnt = wr_grant_cnt + {4'd0, wr_grant_mask[b]};
      wr_ack_cnt   = wr_ack_cnt + {4'd0, wr_ack_mask[b]};
    end
    pending_acks_d = pending_acks_q + {3'd0, wr_grant_cnt} - {3'd0, wr_ack_cnt};
  end

  // ---------------------------------------------------------------------------
  // Stage 3: Next-state logic (drives only *_d signals)
  // ---------------------------------------------------------------------------
  always_comb begin
    logic [15:0] rem_wr_mask;
    logic [15:0] rem_rd_req_mask;
    logic [15:0] rem_rd_rsp_mask;

    state_d            = state_q;
    legal_d            = legal_q;
    tmask_d            = tmask_q;
    base_wcol_d        = base_wcol_q;
    base_off_d         = base_off_q;
    last_blk_d         = last_blk_q;
    blk_d              = blk_q;
    half_d             = half_q;
    cell_d             = cell_q;
    beat_cnt_d         = beat_cnt_q;
    blk_cell_en_d      = blk_cell_en_q;
    pending_mask_d     = pending_mask_q;
    rsp_pending_mask_d = rsp_pending_mask_q;

    rem_wr_mask        = 16'd0;
    rem_rd_req_mask    = 16'd0;
    rem_rd_rsp_mask    = 16'd0;

    case (state_q)
      ST_IDLE: begin
        if (req_valid) begin
          legal_d            = req_legal;
          tmask_d            = req_tmask;
          base_wcol_d        = req_base[8:2];
          base_off_d         = req_base[1:0];
          last_blk_d         = (req_base[1:0] == 2'd0) ? 3'd3 : 3'd4;
          blk_d              = 3'd0;
          half_d             = 1'b0;
          cell_d             = req_base[1:0];
          beat_cnt_d         = 4'd0;
          blk_cell_en_d      = 4'b0000;
          pending_mask_d     = 16'hFFFF;
          rsp_pending_mask_d = 16'hFFFF;

          if (!req_legal) begin
            state_d = req_is_store ? ST_ILL_ST_DRAIN : ST_ILL_LD_EMIT;
          end else begin
            state_d = req_is_store ? ST_ST_COLLECT : ST_LD_HALF;
          end
        end
      end

      ST_ILL_ST_DRAIN: begin
        if (st_beat_fire) begin
          if (beat_cnt_q == 4'd15) begin
            state_d = ST_DONE;
          end else begin
            beat_cnt_d = beat_cnt_q + 4'd1;
          end
        end
      end

      ST_ILL_LD_EMIT: begin
        if (ld_beat_fire) begin
          if (beat_cnt_q == 4'd15) begin
            state_d = ST_IDLE;
          end else begin
            beat_cnt_d = beat_cnt_q + 4'd1;
          end
        end
      end

      ST_ST_COLLECT: begin
        if (st_beat_fire) begin
          blk_cell_en_d[cell_q] = 1'b1;
          if (cell_q == blk_last_cell) begin
            half_d         = 1'b0;
            pending_mask_d = 16'hFFFF;
            state_d        = ST_ST_ISSUE;
          end else begin
            cell_d = cell_q + 2'd1;
          end
        end
      end

      ST_ST_ISSUE: begin
        rem_wr_mask = pending_mask_q & ~wr_grant_mask;
        if (rem_wr_mask == 16'd0) begin
          if (!half_q) begin
            half_d         = 1'b1;
            pending_mask_d = 16'hFFFF;
          end else if (blk_q == last_blk_q) begin
            state_d = (pending_acks_d == 8'd0) ? ST_DONE : ST_ST_WAIT_ACK;
          end else begin
            blk_d         = blk_q + 3'd1;
            cell_d        = 2'd0;
            blk_cell_en_d = 4'b0000;
            state_d       = ST_ST_COLLECT;
          end
        end else begin
          pending_mask_d = rem_wr_mask;
        end
      end

      ST_ST_WAIT_ACK: begin
        if (pending_acks_d == 8'd0) begin
          state_d = ST_DONE;
        end
      end

      ST_DONE: begin
        if (st_done_ready) begin
          state_d = ST_IDLE;
        end
      end

      ST_LD_HALF: begin
        rem_rd_req_mask = pending_mask_q & ~rd_grant_mask;
        rem_rd_rsp_mask = rsp_pending_mask_q & ~rd_rsp_mask;
        if ((rem_rd_req_mask == 16'd0) && (rem_rd_rsp_mask == 16'd0)) begin
          if (!half_q) begin
            half_d             = 1'b1;
            pending_mask_d     = 16'hFFFF;
            rsp_pending_mask_d = 16'hFFFF;
          end else begin
            cell_d  = (blk_q == 3'd0) ? base_off_q : 2'd0;
            state_d = ST_LD_EMIT;
          end
        end else begin
          pending_mask_d     = rem_rd_req_mask;
          rsp_pending_mask_d = rem_rd_rsp_mask;
        end
      end

      ST_LD_EMIT: begin
        if (ld_beat_fire) begin
          if (cell_q == blk_last_cell) begin
            if (blk_q == last_blk_q) begin
              state_d = ST_IDLE;
            end else begin
              blk_d              = blk_q + 3'd1;
              half_d             = 1'b0;
              pending_mask_d     = 16'hFFFF;
              rsp_pending_mask_d = 16'hFFFF;
              state_d            = ST_LD_HALF;
            end
          end else begin
            cell_d = cell_q + 2'd1;
          end
        end
      end

      default: begin
        state_d = ST_IDLE;
      end
    endcase
  end

  // Control state registers
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q            <= ST_IDLE;
      legal_q            <= 1'b0;
      tmask_q            <= '0;
      base_wcol_q        <= '0;
      base_off_q         <= '0;
      last_blk_q         <= '0;
      blk_q              <= '0;
      half_q             <= 1'b0;
      cell_q             <= '0;
      beat_cnt_q         <= '0;
      blk_cell_en_q      <= '0;
      pending_mask_q     <= '0;
      rsp_pending_mask_q <= '0;
      pending_acks_q     <= 8'd0;
    end else begin
      state_q            <= state_d;
      legal_q            <= legal_d;
      tmask_q            <= tmask_d;
      base_wcol_q        <= base_wcol_d;
      base_off_q         <= base_off_d;
      last_blk_q         <= last_blk_d;
      blk_q              <= blk_d;
      half_q             <= half_d;
      cell_q             <= cell_d;
      beat_cnt_q         <= beat_cnt_d;
      blk_cell_en_q      <= blk_cell_en_d;
      pending_mask_q     <= pending_mask_d;
      rsp_pending_mask_q <= rsp_pending_mask_d;
      pending_acks_q     <= pending_acks_d;
    end
  end

  // Staging buffer (unreset payload storage, single writer per row)
  always_ff @(posedge clk) begin
    if (rst_n) begin
      if ((state_q == ST_ST_COLLECT) && st_beat_fire) begin
        for (int r = 0; r < TMEM_ROWS; r++) begin
          stage_buf_q[r][cell_q] <= st_beat_data[r];
        end
      end else if (state_q == ST_LD_HALF) begin
        for (int r = 0; r < TMEM_ROWS; r++) begin
          if (rd_rsp_row_valid[r]) begin
            stage_buf_q[r][0] <= rd_rsp_row_data[r][31:0];
            stage_buf_q[r][1] <= rd_rsp_row_data[r][63:32];
            stage_buf_q[r][2] <= rd_rsp_row_data[r][95:64];
            stage_buf_q[r][3] <= rd_rsp_row_data[r][127:96];
          end
        end
      end
    end
  end

  logic _unused_ok;
  assign _unused_ok = &{1'b0, rd_rsp_tag, wr_ack_tag};

`ifndef SYNTHESIS
  logic [TMEM_BANKS-1:0][WIN_RD_TAG_W-1:0] assert_exp_rd_tag;

  always_comb begin
    logic [3:0] b4;
    logic [4:0] row_b;

    b4    = '0;
    row_b = '0;
    for (int b = 0; b < TMEM_BANKS; b++) begin
      b4                   = 4'(b);
      row_b                = {half_q, b4[3] ^ cur_wcol[0], b4[2:0]};
      assert_exp_rd_tag[b] = WIN_RD_TAG_W'({blk_q[0], row_b});
    end
  end

  always_ff @(posedge clk) begin
    if (rst_n) begin
      if (|wr_ack_mask) begin
        assert (pending_acks_q >= {3'd0, wr_ack_cnt})
          else $error("vbw_tmem_window: received more write ACKs than pending");
      end
      if (state_q == ST_IDLE) begin
        assert (pending_acks_q == 8'd0)
          else $error("vbw_tmem_window: non-zero pending_acks in ST_IDLE");
        assert (!(|wr_ack_valid))
          else $error("vbw_tmem_window: unexpected wr_ack_valid in ST_IDLE");
        assert (!(|rd_rsp_valid))
          else $error("vbw_tmem_window: unexpected rd_rsp_valid in ST_IDLE");
      end
      if (|rd_rsp_mask) begin
        assert (state_q == ST_LD_HALF)
          else $error("vbw_tmem_window: unexpected rd_rsp_valid outside ST_LD_HALF");
      end
      for (int b = 0; b < TMEM_BANKS; b++) begin
        if (rd_rsp_mask[b]) begin
          assert (rsp_pending_mask_q[b] && !pending_mask_q[b])
            else $error("vbw_tmem_window: bank %0d duplicate or unsolicited rd_rsp", b);
          assert (rd_rsp_tag[b] == assert_exp_rd_tag[b])
            else $error("vbw_tmem_window: bank %0d rd_rsp_tag mismatch", b);
        end
      end
    end
  end
`endif
endmodule

`default_nettype wire
