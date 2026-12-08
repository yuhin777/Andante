// Snapshot descriptors at issue. Transfer IDs outlive their line buffers.
module openbpu4_dxa_engine import openbpu4_pkg::*; (
  input logic clk, rst_n, cta_clear,
  input logic dxa_desc_wr_valid,
  input dxa_desc_wr_t dxa_desc_wr,
  output logic [7:0] dxa_desc_valid_o,
  output dxa_desc_t [7:0] dxa_desc_o,
  input logic dxa_issue_req_valid,
  output logic dxa_issue_req_ready,
  input dxa_issue_req_t dxa_issue_req,
  output logic dxa_l2_rd_req_valid,
  input logic dxa_l2_rd_req_ready,
  output dxa_l2_rd_req_t dxa_l2_rd_req,
  input logic dxa_l2_rd_rsp_valid,
  output logic dxa_l2_rd_rsp_ready,
  input dxa_l2_rd_rsp_t dxa_l2_rd_rsp,
  output logic dxa_smem_wr_valid,
  input logic dxa_smem_wr_ready,
  output logic [8:0] dxa_smem_wr_row,
  output logic [1023:0] dxa_smem_wr_data,
  output logic [1:0] dxa_smem_wr_tag,
  input logic dxa_smem_wr_ack_valid,
  input logic [1:0] dxa_smem_wr_ack_tag,
  output logic dxa_complete_tx_valid,
  output dxa_complete_tx_t dxa_complete_tx,
  output logic [15:0][12:0] dxa_pending_lines_o,
  output logic [15:0] dxa_bar_slot_busy_o,
  output logic dxa_drained_o
);
  typedef struct packed {
    logic valid, bound;
    logic [3:0] slot;
    logic [9:0] length, to_generate, to_ack;
  } transfer_t;

  typedef struct packed {
    logic valid;
    logic [1:0] owner;
    logic [8:0] row;
    logic [57:0] address;
    logic [1:0] sent, received;
  } line_t;

  transfer_t [3:0] xfer_q;
  transfer_t ack_entry;
  line_t [3:0] line_q;
  logic [3:0][1:0][511:0] line_buf;
  dxa_issue_req_t head;
  logic [3:0] occupancy;
  logic fifo_valid, pop_ready, pop, issue, generating, allocate;
  logic [3:0] xfer_free, line_free, wr_candidates;
  logic [7:0] rd_candidates;
  logic [1:0] xfer_id, line_id, gen_id_q;
  logic [57:0] gen_addr_q;
  logic [8:0] gen_row_q;
  logic [2:0] rd_idx, rd_cursor_q, rsp_idx;
  logic [1:0] wr_idx, wr_cursor_q;
  logic rd_fire, wr_fire, final_ack;
  logic [15:0][13:0] pending_next;

  blackwell_fifo #(.WIDTH($bits(dxa_issue_req_t)), .DEPTH(8)) u_fifo (
    .clk, .rst_n,
    .in_valid(dxa_issue_req_valid), .in_ready(dxa_issue_req_ready),
    .in_payload(dxa_issue_req), .out_valid(fifo_valid), .out_ready(pop_ready),
    .out_payload(head), .occupancy
  );

  // Allocation uses pre-edge free masks. Only a FIFO pop bypasses capacity.
  always_comb begin
    xfer_id = '0;
    line_id = '0;
    for (int i = 3; i >= 0; i--) begin
      xfer_free[i] = !xfer_q[i].valid;
      line_free[i] = !line_q[i].valid;
      if (xfer_free[i]) xfer_id = 2'(i);
      if (line_free[i]) line_id = 2'(i);
      rd_candidates[2*i+:2] = {2{line_q[i].valid}} & ~line_q[i].sent;
      wr_candidates[i] = line_q[i].valid && (&line_q[i].received);
    end
  end
  assign generating = xfer_q[gen_id_q].to_generate != '0;
  assign pop_ready = !generating && (|xfer_free);
  assign pop = fifo_valid && pop_ready;
  assign issue = dxa_issue_req_valid && dxa_issue_req_ready;
  assign allocate = generating && (|line_free);
  assign dxa_drained_o = occupancy == '0 && (&xfer_free);

  // A stalled selector moves its cursor to the selected ID, keeping that
  // payload first even if a different line becomes eligible next cycle.
  always_comb begin
    rd_idx = rd_cursor_q;
    wr_idx = wr_cursor_q;
    for (int k = 7; k >= 0; k--)
      if (rd_candidates[rd_cursor_q + 3'(k)]) rd_idx = rd_cursor_q + 3'(k);
    for (int k = 3; k >= 0; k--)
      if (wr_candidates[wr_cursor_q + 2'(k)]) wr_idx = wr_cursor_q + 2'(k);
  end

  assign dxa_l2_rd_req_valid = |rd_candidates;
  assign dxa_l2_rd_req.line_addr = line_q[rd_idx[2:1]].address + {57'd0, rd_idx[0]};
  assign dxa_l2_rd_req.burst_tag = rd_idx;
  assign rd_fire = dxa_l2_rd_req_valid && dxa_l2_rd_req_ready;
  assign dxa_l2_rd_rsp_ready = 1'b1;
  assign rsp_idx = dxa_l2_rd_rsp.burst_tag;
  assign dxa_smem_wr_valid = |wr_candidates;
  assign dxa_smem_wr_row = line_q[wr_idx].row;
  assign dxa_smem_wr_tag = line_q[wr_idx].owner;
  assign dxa_smem_wr_data = line_buf[wr_idx];
  assign wr_fire = dxa_smem_wr_valid && dxa_smem_wr_ready;

  assign ack_entry = xfer_q[dxa_smem_wr_ack_tag];
  assign final_ack = dxa_smem_wr_ack_valid && ack_entry.valid &&
                     ack_entry.to_generate == '0 && ack_entry.to_ack == 10'd1;
  assign dxa_complete_tx_valid = final_ack && ack_entry.bound;
  assign dxa_complete_tx = {ack_entry.slot, ack_entry.length, 7'b0};

  // Charge the full length from FIFO admission through the last ACK.
  always_comb begin
    for (int s = 0; s < 16; s++) begin
      logic [13:0] add_lines, sub_lines;
      add_lines = issue && dxa_issue_req.bar_en && dxa_issue_req.bar_slot == 4'(s) ?
                  {4'b0, dxa_issue_req.tile_lines} : 14'd0;
      sub_lines = dxa_complete_tx_valid && ack_entry.slot == 4'(s) ?
                  {4'b0, ack_entry.length} : 14'd0;
      pending_next[s] = {1'b0, dxa_pending_lines_o[s]} + add_lines - sub_lines;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      dxa_desc_valid_o <= '0;
      dxa_desc_o <= '0;
      dxa_pending_lines_o <= '0;
    end else begin
      if (dxa_desc_wr_valid) begin
        dxa_desc_valid_o[dxa_desc_wr.slot] <= 1'b1;
        dxa_desc_o[dxa_desc_wr.slot] <= dxa_desc_wr.desc;
      end
      for (int s = 0; s < 16; s++) dxa_pending_lines_o[s] <= pending_next[s][12:0];
    end
  end

  for (genvar s = 0; s < 16; s++) begin : gen_busy
    assign dxa_bar_slot_busy_o[s] = dxa_pending_lines_o[s] != '0;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      xfer_q <= '0;
      gen_id_q <= '0;
      gen_addr_q <= '0;
      gen_row_q <= '0;
      rd_cursor_q <= '0;
      wr_cursor_q <= '0;
      line_q <= '0;
    end else begin
      if (pop) begin
        xfer_q[xfer_id] <= {1'b1, head.bar_en, head.bar_slot, {3{head.tile_lines}}};
        gen_id_q <= xfer_id;
        gen_addr_q <= head.global_addr[63:6];
        gen_row_q <= head.smem_row;
      end
      if (allocate) begin
        line_q[line_id] <= {1'b1, gen_id_q, gen_row_q, gen_addr_q, 4'b0};
        xfer_q[gen_id_q].to_generate <= xfer_q[gen_id_q].to_generate - 10'd1;
        gen_row_q <= gen_row_q + 9'd1;
        gen_addr_q <= gen_addr_q + 58'd2;
      end
      if (dxa_l2_rd_req_valid) rd_cursor_q <= rd_idx + {2'b0, rd_fire};
      if (rd_fire) line_q[rd_idx[2:1]].sent[rd_idx[0]] <= 1'b1;
      if (dxa_l2_rd_rsp_valid && !dxa_l2_rd_rsp.err)
        line_q[rsp_idx[2:1]].received[rsp_idx[0]] <= 1'b1;
      if (dxa_smem_wr_valid) wr_cursor_q <= wr_idx + {1'b0, wr_fire};
      if (wr_fire) line_q[wr_idx].valid <= 1'b0;
      if (dxa_smem_wr_ack_valid) begin
        xfer_q[dxa_smem_wr_ack_tag].to_ack <= ack_entry.to_ack - 10'd1;
        if (final_ack) xfer_q[dxa_smem_wr_ack_tag].valid <= 1'b0;
      end
    end
  end

  always_ff @(posedge clk) begin
    if (rst_n && dxa_l2_rd_rsp_valid && !dxa_l2_rd_rsp.err)
      line_buf[rsp_idx[2:1]][rsp_idx[0]] <= dxa_l2_rd_rsp.data;
  end

`ifndef SYNTHESIS
  assert property (@(posedge clk) disable iff (!rst_n) dxa_desc_wr_valid |->
                   dxa_desc_wr.desc.global_base[5:0] == '0 &&
                   dxa_desc_wr.desc.tile_lines != '0 &&
                   dxa_desc_wr.desc.tile_lines <= 10'd512 &&
                   {21'd0, dxa_desc_wr.desc.tile_lines, 1'b0} <= dxa_desc_wr.desc.total_bursts &&
                   dxa_desc_wr.desc.global_base >= DdrBase &&
                   ({1'b0, dxa_desc_wr.desc.global_base} +
                    {27'd0, dxa_desc_wr.desc.total_bursts, 6'd0}) <= {1'b1, 64'd0});
  assert property (@(posedge clk) disable iff (!rst_n) issue |->
                   dxa_issue_req.global_addr[5:0] == '0 && dxa_issue_req.tile_lines != '0 &&
                   {2'd0, dxa_issue_req.smem_row} + {1'b0, dxa_issue_req.tile_lines} <= 11'd512);
  assert property (@(posedge clk) disable iff (!rst_n)
                   dxa_l2_rd_req_valid && !dxa_l2_rd_req_ready |=>
                   dxa_l2_rd_req_valid && $stable(dxa_l2_rd_req));
  assert property (@(posedge clk) disable iff (!rst_n)
                   dxa_l2_rd_rsp_valid && !dxa_l2_rd_rsp.err |->
                   line_q[rsp_idx[2:1]].valid && line_q[rsp_idx[2:1]].sent[rsp_idx[0]] &&
                   !line_q[rsp_idx[2:1]].received[rsp_idx[0]]);
  assert property (@(posedge clk) disable iff (!rst_n) dxa_smem_wr_valid && !dxa_smem_wr_ready |=>
                   dxa_smem_wr_valid && $stable({dxa_smem_wr_tag, dxa_smem_wr_data, dxa_smem_wr_row}));
  assert property (@(posedge clk) disable iff (!rst_n) wr_fire |=>
                   dxa_smem_wr_ack_valid && dxa_smem_wr_ack_tag == $past(dxa_smem_wr_tag));
  assert property (@(posedge clk) disable iff (!rst_n) dxa_smem_wr_ack_valid |->
                   $past(wr_fire) && ack_entry.valid && ack_entry.to_ack != '0);
  assert property (@(posedge clk) disable iff (!rst_n) dxa_complete_tx_valid |->
                   dxa_pending_lines_o[ack_entry.slot] >= {3'b0, ack_entry.length});
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear |-> dxa_drained_o);
  assert property (@(posedge clk) disable iff (!rst_n) dxa_drained_o |-> dxa_pending_lines_o == '0);
  for (genvar s = 0; s < 16; s++) begin : gen_bound
    assert property (@(posedge clk) disable iff (!rst_n) pending_next[s] <= 14'd6144);
  end
`endif
endmodule
