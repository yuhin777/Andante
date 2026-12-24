// Overlap one query read with unpacking, then stream K with four credits.
// Each in-order group of sixteen keys occupies one complete 1RW bank.
// The L2 response tag identifies its destination even across group boundaries.
module openbpu4_stream_fetch import openbpu4_pkg::*; (
  input  logic clk, rst_n, clear_i, start_i,
  input  logic [57:0] q_base_i, k_base_i,
  input  logic [1:0] q_live_i,
  input  logic h64_i,
  input  logic [15:0] groups_i,
  output logic rd_valid_o,
  input  logic rd_ready_i,
  output idx_l2_rd_req_t rd_o,
  input  logic rsp_valid_i,
  output logic rsp_ready_o,
  input  idx_l2_rd_rsp_t rsp_i,
  output logic q_wr_o, scale_wr_o, weight_wr_o,
  output logic [6:0] q_addr_o,
  output logic [1:0] q_slice_o,
  output logic [127:0] q_data_o,
  input  logic [15:0] group_i,
  input  logic key_rd_i, release_i,
  input  logic [4:0] key_line_i,
  output logic [511:0] key_data_o,
  output logic slot_ready_o
);
  logic query_q, row_q, pending_q, unpack_q, keys_q;
  logic [57:0] addr_q, first_key_q;
  logic [4:0] line_q;
  logic [1:0] block_q;
  logic [3:0] word_q;
  logic [511:0] reply_q;
  logic [15:0] fill_q;
  logic [1:0] full_q;
  logic [3:0] live_q;
  logic [3:0][5:0] dest_q;
  logic held_q;
  logic [1:0] held_tag_q, free_tag, tag;
  logic k_slot;
  logic [4:0] k_line;
  logic q_issue, q_commit, k_issue, k_commit;

  // The engine increments group_i on release. Only that group and its
  // successor may own a bank. Q programming precedes the first K offer.
  // Neither a same-edge reply nor a bank release can fund an issue.
  always_comb begin
    free_tag = 2'd3;
    for (int t = 2; t >= 0; t--)
      if (!live_q[t]) free_tag = 2'(t);
  end
  assign tag = query_q ? 2'd0 : held_q ? held_tag_q : free_tag;
  wire last_q_line = line_q == 5'd17 && block_q == (h64_i ? 2'd3 : 2'd1) &&
                     (row_q || !q_live_i[1]);
  assign rd_valid_o = (query_q && !pending_q && !(unpack_q && last_q_line)) ||
                      (keys_q && !(&live_q) && fill_q < groups_i && fill_q < group_i + 16'd2);
  assign rd_o = '{line_addr:addr_q, burst_tag:{1'b0,tag}};
  assign rsp_ready_o = !unpack_q || q_commit;
  assign q_issue = rd_valid_o && rd_ready_i && query_q;
  assign k_issue = rd_valid_o && rd_ready_i && keys_q;
  assign k_commit = rsp_valid_i && keys_q;
  assign {k_slot,k_line} = dest_q[rsp_i.burst_tag[1:0]];

  // A lower tag may become free while L2 is stalling the current offer.
  // Reserve the offered tag locally until the address handshake.
  always_ff @(posedge clk) begin
    if (!rst_n || clear_i || start_i) begin
      live_q <= '0;
      held_q <= 1'b0;
    end else begin
      held_q <= rd_valid_o && !rd_ready_i;
      if (rd_valid_o && !rd_ready_i) held_tag_q <= tag;
      if (k_issue) dest_q[tag] <= {fill_q[0],line_q};
      for (int t = 0; t < 4; t++) begin
        if (k_issue && tag == 2'(t)) live_q[t] <= 1'b1;
        else if (k_commit && rsp_i.burst_tag == 3'(t)) live_q[t] <= 1'b0;
      end
    end
  end

  // The grant advances the Q address. Only the final slice advances
  // the unpack coordinates. L2 holds an early reply until this edge,
  // when the old line is consumed and the next line can replace it.
  assign q_wr_o = unpack_q && !line_q[4];
  assign scale_wr_o = unpack_q && line_q == 5'd16;
  assign weight_wr_o = unpack_q && line_q == 5'd17;
  assign q_addr_o = {row_q,block_q,line_q[4] ? word_q : {line_q[2:0],word_q[1]}};
  assign q_slice_o = {line_q[3],word_q[0]};
  assign q_data_o = reply_q[127:0];
  assign q_commit = unpack_q && word_q == (line_q[4] ? 4'd15 : 4'd3);

  always_ff @(posedge clk) begin
    if (!rst_n || clear_i) begin
      query_q <= 1'b0;
      keys_q <= 1'b0;
      pending_q <= 1'b0;
      unpack_q <= 1'b0;
      fill_q <= '0;
    end else if (start_i) begin
      query_q <= |q_live_i;
      keys_q <= 1'b0;
      row_q <= !q_live_i[0];
      addr_q <= q_base_i + (!q_live_i[0] ? (h64_i ? 58'd72 : 58'd36) : 58'd0);
      first_key_q <= k_base_i;
      block_q <= '0;
      line_q <= '0;
      fill_q <= '0;
    end else begin
      if (q_issue) begin
        pending_q <= 1'b1;
        addr_q <= addr_q + 58'd1;
      end
      if (rsp_valid_i && rsp_ready_o && query_q) begin
        pending_q <= 1'b0;
        unpack_q <= 1'b1;
        reply_q <= rsp_i.data;
        word_q <= '0;
      end else if (unpack_q) begin
        reply_q <= line_q[4] ? {32'b0,reply_q[511:32]} : {128'b0,reply_q[511:128]};
        word_q <= word_q + 4'd1;
        if (q_commit) unpack_q <= 1'b0;
      end

      if (q_commit) begin
        line_q <= line_q + 5'd1;
        if (line_q == 5'd17) begin
          line_q <= '0;
          block_q <= block_q + 2'd1;
          if (block_q == (h64_i ? 2'd3 : 2'd1)) begin
            block_q <= '0;
            if (!row_q && q_live_i[1]) row_q <= 1'b1;
            else begin
              query_q <= 1'b0;
              keys_q <= 1'b1;
              addr_q <= first_key_q;
            end
          end
        end
      end else if (k_issue) begin
        addr_q <= addr_q + 58'd1;
        line_q <= line_q == 5'd16 ? 5'd0 : line_q + 5'd1;
        if (line_q == 5'd16) fill_q <= fill_q + 16'd1;
      end
    end
  end

  // A bank closes on its seventeenth reply, which can be any line.
  // The registered read select preserves the old data across a release.
  logic [1:0][511:0] read_q;
  logic read_slot_q;
  for (genvar s = 0; s < 2; s++) begin : g_key
    logic [4:0] received_q;
    logic [511:0] lines [17];
    always_ff @(posedge clk) begin
      if (k_commit && k_slot == s) lines[k_line] <= rsp_i.data;
      else if (key_rd_i && group_i[0] == s) read_q[s] <= lines[key_line_i];
    end
    always_ff @(posedge clk) begin
      if (!rst_n || clear_i || start_i || (release_i && group_i[0] == s))
        received_q <= '0;
      else if (k_commit && k_slot == s) received_q <= received_q + 5'd1;
    end
    assign full_q[s] = received_q == 5'd17;
  end
  always_ff @(posedge clk) if (key_rd_i) read_slot_q <= group_i[0];
  assign key_data_o = read_q[read_slot_q];
  assign slot_ready_o = full_q[group_i[0]];

`ifndef SYNTHESIS
  assert property (@(posedge clk) disable iff (!rst_n || clear_i || start_i)
                   1'b1 |=> group_i == $past(group_i) + 16'($past(release_i)));

  // L2 suppresses replies during fault drain and owns stale transactions.
  always_ff @(posedge clk) if (rst_n && !clear_i) begin
    if (rsp_valid_i) begin
      assert (!rsp_i.err && !rsp_i.burst_tag[2]);
      if (query_q) begin
        assert (pending_q && rsp_i.burst_tag == 0);
      end else begin
        assert (keys_q && live_q[rsp_i.burst_tag[1:0]]);
        assert (!full_q[k_slot] && k_line < 5'd17);
      end
    end
    if (key_rd_i || release_i) assert (slot_ready_o);
    if (key_rd_i) assert (key_line_i < 5'd17 && !(k_commit && k_slot == group_i[0]));
    if (k_issue) assert (!live_q[tag] && line_q < 5'd17);
    if (unpack_q) assert (query_q);
    if (q_commit && last_q_line) assert (!pending_q && !rd_valid_o);
    if (!start_i) assert (group_i <= fill_q && fill_q <= group_i + 16'd2);
  end
`endif
endmodule
