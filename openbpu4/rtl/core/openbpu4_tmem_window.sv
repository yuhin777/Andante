module openbpu4_tmem_window
  import openbpu4_pkg::*;
  import openbpu4_tensor_pkg::*;
(
  input logic clk,
  input logic rst_n,
  input logic cta_clear,
  input logic win_cmd_valid,
  output logic win_cmd_ready,
  input win_cmd_t win_cmd,
  output win_active_t win_active_o,
  output logic win_freg_wr_valid,
  input logic win_freg_wr_ready,
  output win_freg_wr_t win_freg_wr,
  output logic win_freg_rd_req_valid,
  output win_freg_rd_req_t win_freg_rd_req,
  input logic [255:0] win_freg_rd_rsp_data,
  output logic async_ireg_wr_valid,
  input logic async_ireg_wr_ready,
  output async_ireg_wr_t async_ireg_wr,
  output logic [7:0][15:0] win_freg_busy_o,
  output logic [7:0][31:1] win_ireg_busy_o,
  output logic [1:0] win_dep_rg_o,
  output logic [8:0] win_dep_col_lo_o,
  output logic [8:0] win_dep_col_hi_o,
  output logic win_dep_is_st16_o,
  input logic win_dep_ok_i,
  output logic [15:0] win_rd_req_valid,
  input logic [15:0] win_rd_req_ready,
  output win_rd_req_t [15:0] win_rd_req,
  input logic [15:0] win_rd_rsp_valid,
  output logic [15:0] win_rd_rsp_ready,
  input win_rd_rsp_t [15:0] win_rd_rsp,
  output logic [15:0] win_wr_req_valid,
  input logic [15:0] win_wr_req_ready,
  output win_wr_req_t [15:0] win_wr_req,
  input logic [15:0] win_wr_ack_valid,
  output logic [15:0] win_wr_ack_ready,
  input win_wr_ack_t [15:0] win_wr_ack,
  output logic win_st16_valid_set_en,
  output logic [1:0] win_st16_rg,
  output logic [8:0] win_st16_base,
  input logic [3:0][511:0] valid_map_i,
  output logic drained_o
);
  typedef enum logic [3:0] {
    IDLE, READ_BLOCK, READ_DONE, LD_EMIT, LD_DONE, ST_REQ, ST_CAP, ST_ISSUE, ST_ACK
  } state_t;
  state_t state_q;
  win_cmd_t cmd_q;
  logic [2:0] blk_q;
  logic [1:0] cell_q;
  logic [3:0] freg_q, cell_en_q;
  logic [7:0] sent_q, received_q, grants, replies;
  logic [7:0][3:0][31:0] stage_q;
  logic [5:0] pending_q, pending_d;
  logic [6:0] block_col;
  logic group_sel, block_sent, block_received;
  logic complete, hold_valid_q;
  async_ireg_wr_t hold_q, result;

  assign win_cmd_ready = state_q == IDLE && !hold_valid_q && !cta_clear;
  assign drained_o = state_q == IDLE && !hold_valid_q &&
                     win_ireg_busy_o == '0 && win_freg_busy_o == '0;
  assign block_col = cmd_q.col[8:2] + 7'(blk_q);
  assign group_sel = block_col[0] ^ cmd_q.rg[0];
  assign win_dep_rg_o = cmd_q.rg;
  assign win_dep_is_st16_o = win_active_o.is_st16;
  assign win_dep_col_lo_o = win_active_o.is_st16 ? win_active_o.col_lo : {block_col, 2'b00};
  assign win_dep_col_hi_o = win_active_o.is_st16 ? win_active_o.col_hi : {block_col, 2'b11};
  assign win_rd_rsp_ready = '1;
  assign win_wr_ack_ready = '1;
  for (genvar b = 0; b < 16; b++) begin : g_bank
    localparam logic [2:0] ROW = 3'(b % 8);
    wire selected = group_sel == 1'(b / 8) && win_dep_ok_i && !sent_q[ROW];
    assign win_rd_req_valid[b] = state_q == READ_BLOCK && selected;
    assign win_wr_req_valid[b] = state_q == ST_ISSUE && selected;
    assign win_rd_req[b] = {cmd_q.rg, block_col[6:1], blk_q, ROW};
    assign win_wr_req[b] = {cmd_q.rg, block_col[6:1], cell_en_q, stage_q[ROW], blk_q, ROW};
  end
  wire [15:0] wr_fire = win_wr_req_valid & win_wr_req_ready;
  wire [15:0] rd_fire = win_rd_req_valid & win_rd_req_ready;
  assign grants = wr_fire[7:0] | wr_fire[15:8] | rd_fire[7:0] | rd_fire[15:8];
  assign replies = win_rd_rsp_valid[7:0] | win_rd_rsp_valid[15:8];
  assign block_sent = &(sent_q | grants);
  assign block_received = &(received_q | replies);
  wire [5:0] ack_count = 6'($countones(win_wr_ack_valid));
  assign pending_d = pending_q + 6'($countones(wr_fire)) - ack_count;
  // Only ST_ISSUE can add writes. Keep grant selection out of ST_ACK publication.
  assign win_st16_valid_set_en = state_q == ST_ACK && pending_q == ack_count;
  assign win_st16_rg = cmd_q.rg;
  assign win_st16_base = cmd_q.col;
  // Reuse the synchronous RF port every cycle within a four-column
  // block. Stop requesting at the last occupied cell until all banks grant.
  wire next_cell = state_q == ST_CAP && cell_q != 2'd3 && freg_q != 4'd15;
  assign win_freg_rd_req_valid = state_q == ST_REQ || next_cell;
  assign win_freg_rd_req = {cmd_q.wid, freg_q + 4'(next_cell)};
  assign win_freg_wr_valid = state_q == LD_EMIT;
  assign complete = win_st16_valid_set_en || state_q == READ_DONE || state_q == LD_DONE;
  assign async_ireg_wr_valid = hold_valid_q || (complete && cmd_q.rd != '0);
  assign async_ireg_wr = hold_valid_q ? hold_q : result;
  always_comb begin
    result = {cmd_q.wid, cmd_q.rd, 8'hff, 512'd0};
    win_freg_wr = {cmd_q.wid, freg_q, 8'hff, 1'b1, 256'h0};
    for (int i = 0; i < 8; i++) begin
      win_freg_wr.data32[32*i+:32] = valid_map_i[cmd_q.rg][cmd_q.col + 9'(freg_q)] ?
                                     stage_q[i][cell_q] : 32'hffff_ffff;
      if (state_q == READ_DONE) result.data[64*i+:32] = stage_q[i][cell_q];
    end
  end

  // Each register index advances once per architectural column. The cell
  // counter wraps independently, also for the two partial endpoint blocks.
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      state_q <= IDLE;
      win_active_o <= '0;
      win_freg_busy_o <= '0;
      win_ireg_busy_o <= '0;
      hold_valid_q <= 1'b0;
      pending_q <= '0;
      sent_q <= '0;
      received_q <= '0;
    end else begin
      pending_q <= pending_d;
      if (async_ireg_wr_valid && async_ireg_wr_ready) begin
        hold_valid_q <= 1'b0;
        win_ireg_busy_o[async_ireg_wr.wid][async_ireg_wr.rd] <= 1'b0;
      end
      if (complete) begin
        state_q <= IDLE;
        win_active_o.busy <= 1'b0;
        win_active_o.is_st16 <= 1'b0;
        if (cmd_q.rd != '0 && !async_ireg_wr_ready) begin
          hold_valid_q <= 1'b1;
          hold_q <= result;
        end
      end
      case (state_q)
        IDLE: if (win_cmd_valid && win_cmd_ready) begin
          cmd_q <= win_cmd;
          win_active_o <= {1'b1, win_cmd.op == 2'd1, win_cmd.rg, win_cmd.col,
                           win_cmd.op == 2'd2 ? win_cmd.col : win_cmd.col + 9'd15};
          if (win_cmd.op != 2'd2) win_freg_busy_o[win_cmd.wid] <= '1;
          if (win_cmd.rd != '0) win_ireg_busy_o[win_cmd.wid][win_cmd.rd] <= 1'b1;
          blk_q <= '0;
          freg_q <= '0;
          cell_q <= win_cmd.col[1:0];
          cell_en_q <= '0;
          sent_q <= '0;
          received_q <= '0;
          state_q <= win_cmd.op == 2'd1 ? ST_REQ : READ_BLOCK;
        end
        READ_BLOCK: begin
          sent_q <= sent_q | grants;
          received_q <= received_q | replies;
          for (int i = 0; i < 8; i++)
            if (replies[i]) stage_q[i] <= win_rd_rsp[{group_sel, i[2:0]}].data;
          if (block_received) begin
            sent_q <= '0;
            received_q <= '0;
            state_q <= cmd_q.op == 2'd2 ? READ_DONE : LD_EMIT;
          end
        end
        LD_EMIT: if (win_freg_wr_ready) begin
          win_freg_busy_o[cmd_q.wid][freg_q] <= 1'b0;
          freg_q <= freg_q + 4'd1;
          cell_q <= cell_q + 2'd1;
          if (freg_q == 4'd15) state_q <= LD_DONE;
          else if (cell_q == 2'd3) begin
            blk_q <= blk_q + 3'd1;
            state_q <= READ_BLOCK;
          end
        end
        ST_REQ: state_q <= ST_CAP;
        ST_CAP: begin
          for (int i = 0; i < 8; i++) stage_q[i][cell_q] <= win_freg_rd_rsp_data[32*i+:32];
          cell_en_q[cell_q] <= 1'b1;
          win_freg_busy_o[cmd_q.wid][freg_q] <= 1'b0;
          if (!next_cell) state_q <= ST_ISSUE;
          else begin
            cell_q <= cell_q + 2'd1;
            freg_q <= freg_q + 4'd1;
          end
        end
        ST_ISSUE: begin
          sent_q <= sent_q | grants;
          if (block_sent) begin
            sent_q <= '0;
            cell_en_q <= '0;
            if (freg_q == 4'd15) state_q <= ST_ACK;
            else begin
              blk_q <= blk_q + 3'd1;
              cell_q <= '0;
              freg_q <= freg_q + 4'd1;
              state_q <= ST_REQ;
            end
          end
        end
        default: ; // LD_DONE, READ_DONE and ST_ACK use the common completion path.
      endcase
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n) begin
    if (cta_clear) assert (drained_o);
    if (win_cmd_valid && win_cmd_ready) begin
      assert (win_cmd.op != 2'd3);
      if (win_cmd.op == 2'd2) begin
        assert (valid_map_i[win_cmd.rg][win_cmd.col]);
      end else assert (win_cmd.col <= 9'd496);
    end
    if (state_q == IDLE)
      assert (!win_active_o.busy && !win_active_o.is_st16 && pending_q == '0 &&
              win_rd_rsp_valid == '0 && win_wr_ack_valid == '0);
    if (win_freg_rd_req_valid) assert (win_freg_busy_o[cmd_q.wid][win_freg_rd_req.freg_idx]);
    if (async_ireg_wr_valid) assert (async_ireg_wr.rd != '0);
    assert (int'(pending_q) >= $countones(win_wr_ack_valid));
    if (state_q == ST_ACK) assert (wr_fire == '0);
    assert (win_st16_valid_set_en == (state_q == ST_ACK && pending_d == '0));
    for (int b = 0; b < 16; b++) begin
      if (win_rd_rsp_valid[b])
        assert (state_q == READ_BLOCK && win_rd_rsp[b].tag == {blk_q, b[2:0]} &&
                b[3] == group_sel && !received_q[b[2:0]]);
      if (win_wr_ack_valid[b]) assert (win_wr_ack[b][2:0] == b[2:0]);
    end
  end
  assert property (@(posedge clk) disable iff (!rst_n)
      win_freg_rd_req_valid |=> state_q == ST_CAP &&
      freg_q == $past(win_freg_rd_req.freg_idx));
  assert property (@(posedge clk) disable iff (!rst_n)
      async_ireg_wr_valid && !async_ireg_wr_ready |=>
      async_ireg_wr_valid && $stable(async_ireg_wr));
  assert property (@(posedge clk) disable iff (!rst_n)
      win_st16_valid_set_en |=> !win_active_o.busy && !win_active_o.is_st16);
`endif
endmodule
