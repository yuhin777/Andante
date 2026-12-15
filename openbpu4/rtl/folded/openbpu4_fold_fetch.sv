// One logical read tag per engine, occupied through the last internal write.
// A full K slot can overlap the other slot's fill, even across merge stops.
module openbpu4_fold_fetch import openbpu4_pkg::*; (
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
  input  logic slot_i, key_rd_i, release_i,
  input  logic [4:0] key_line_i,
  output logic [511:0] key_data_o,
  output logic slot_ready_o
);
  logic query_q, row_q, pending_q, unpack_q;
  logic [57:0] addr_q, first_key_q;
  logic [4:0] line_q;
  logic [1:0] block_q;
  logic [3:0] word_q;
  logic [511:0] reply_q;
  logic [15:0] fill_q;
  logic [1:0] full_q;
  logic q_commit, k_commit;

  // All Q blocks precede the linear K stream. Word writes use a shift
  // register to avoid an arbitrary 512-bit crossbar in the Q slices.
  assign rd_valid_o = !pending_q && (query_q || (fill_q < groups_i && !full_q[fill_q[0]]));
  assign rd_o = '{line_addr:addr_q, burst_tag:3'b0};
  assign rsp_ready_o = 1'b1;
  assign q_wr_o = unpack_q && !line_q[4];
  assign scale_wr_o = unpack_q && line_q == 5'd16;
  assign weight_wr_o = unpack_q && line_q == 5'd17;
  assign q_addr_o = {row_q, block_q, line_q[4] ? word_q : {line_q[2:0], word_q[1]}};
  assign q_slice_o = {line_q[3], word_q[0]};
  assign q_data_o = reply_q[127:0];
  assign q_commit = unpack_q && word_q == (line_q[4] ? 4'd15 : 4'd3);
  assign k_commit = rsp_valid_i && !query_q;

  always_ff @(posedge clk) begin
    if (!rst_n || clear_i) begin
      query_q <= 1'b0;
      pending_q <= 1'b0;
      unpack_q <= 1'b0;
      fill_q <= '0;
    end else if (start_i) begin
      query_q <= |q_live_i;
      row_q <= !q_live_i[0];
      addr_q <= q_base_i + (!q_live_i[0] ? (h64_i ? 58'd72 : 58'd36) : 58'd0);
      first_key_q <= k_base_i;
      block_q <= '0;
      line_q <= '0;
      fill_q <= '0;
    end else begin
      if (rd_valid_o && rd_ready_i) pending_q <= 1'b1;
      if (rsp_valid_i && query_q) begin
        unpack_q <= 1'b1;
        reply_q <= rsp_i.data;
        word_q <= '0;
      end else if (unpack_q) begin
        reply_q <= line_q[4] ? {32'b0, reply_q[511:32]} : {128'b0, reply_q[511:128]};
        word_q <= word_q + 4'd1;
        if (q_commit) unpack_q <= 1'b0;
      end

      if (q_commit || k_commit) begin
        pending_q <= 1'b0;
        line_q <= line_q + 5'd1;
        addr_q <= addr_q + 58'd1;
        if (query_q && line_q == 5'd17) begin
          line_q <= '0;
          block_q <= block_q + 2'd1;
          if (block_q == (h64_i ? 2'd3 : 2'd1)) begin
            block_q <= '0;
            if (!row_q && q_live_i[1]) row_q <= 1'b1;
            else begin
              query_q <= 1'b0;
              addr_q <= first_key_q;
            end
          end
        end else if (!query_q && line_q == 5'd16) begin
          line_q <= '0;
          fill_q <= fill_q + 16'd1;
        end
      end
    end
  end

  // Capture a reply on receipt. A released slot is reusable only on the
  // following edge. Slot selection is stable through the final rank slot.
  logic [1:0][511:0] read_q;
  for (genvar s = 0; s < 2; s++) begin : g_key
    logic [511:0] lines [17];
    always_ff @(posedge clk) begin
      if (k_commit && fill_q[0] == s) lines[line_q] <= rsp_i.data;
      else if (key_rd_i && slot_i == s) read_q[s] <= lines[key_line_i];
    end
    always_ff @(posedge clk) begin
      if (!rst_n || clear_i || start_i) full_q[s] <= 1'b0;
      else if (release_i && slot_i == s) full_q[s] <= 1'b0;
      else if (k_commit && fill_q[0] == s && line_q == 5'd16) full_q[s] <= 1'b1;
    end
  end
  assign key_data_o = read_q[slot_i];
  assign slot_ready_o = full_q[slot_i];

`ifndef SYNTHESIS
  // AXI errors are routed directly from L2. A reply here must be the sole
  // accepted tag. L2 suppresses local replies during failed launch drain.
  always_ff @(posedge clk) if (rst_n && !clear_i) begin
    if (rsp_valid_i) assert (pending_q && !unpack_q && !rsp_i.err && rsp_i.burst_tag == 0);
    if (key_rd_i || release_i) assert (slot_ready_o);
    if (key_rd_i) assert (key_line_i < 5'd17);
    if (k_commit) assert (!full_q[fill_q[0]] && line_q < 5'd17 && fill_q < groups_i);
    if (unpack_q) assert (query_q && pending_q && !rd_valid_o);
  end
`endif
endmodule
