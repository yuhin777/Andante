// One accepted two-row tile. The router validates the descriptor before
// start. L2 owns external drain after clear, including outstanding writes.
module openbpu4_fold_engine import openbpu4_pkg::*; (
  input  logic clk, rst_n, clear_i, start_i,
  input  logic native_i,
  input  cim_beat_t native_beat_i,
  output logic [1:0][31:0] native_data_o,
  output logic fp4_owned_o,
  input  logic [511:0] desc_i,
  output logic busy_o,
  output logic rd_valid_o,
  input  logic rd_ready_i,
  output idx_l2_rd_req_t rd_o,
  input  logic rsp_valid_i,
  output logic rsp_ready_o,
  input  idx_l2_rd_rsp_t rsp_i,
  output logic wr_valid_o,
  input  logic wr_ready_i, wr_retire_i,
  output logic [63:0] wr_addr_o,
  output logic [511:0] wr_data_o,
  output logic fault_o, fault_row_o,
  output logic [IdxIdBits-1:0] fault_id_o,
  output logic [5:0] fault_head_o
);
  logic [1:0][IdxIdBits:0] bounds, bounds_q;
  logic [IdxIdBits:0] max_bound;
  logic h64_q;
  // A live group needs IdxIdBits-4 bits. Keep one extra bit for
  // ceil(V/16) and the one-past-last group after release.
  localparam int GroupCountBits = IdxIdBits - 3;
  logic [GroupCountBits-1:0] group_q, groups_q;
  logic q_wr, scale_wr, weight_wr, key_rd, release_key, slot_ready;
  logic [6:0] q_addr;
  logic [1:0] q_slice;
  logic [127:0] q_data;
  logic [4:0] key_line;
  logic [511:0] key_data;
  logic group_start, group_done, rank_valid, rank_row;
  logic chain, clearing, advance;
  logic word_valid, word_last, word_ready;
  logic [31:0] word_data;
  logic [IdxIdBits-1:0] rank_id;
  logic [31:0] rank;
  // Passive E12 probes. Hardware does not depend on the observation path.
  logic issue, live, input_wait, select_merge;
  assign bounds = {desc_i[288+:IdxIdBits+1],desc_i[256+:IdxIdBits+1]};
  assign max_bound = bounds[0] > bounds[1] ? bounds[0] : bounds[1];

  always_ff @(posedge clk) begin
    if (!rst_n || clear_i) begin
      groups_q <= '0;
      group_q <= '0;
    end else if (start_i) begin
      bounds_q <= bounds;
      h64_q <= desc_i[225];
      groups_q <= max_bound[IdxIdBits:4] + GroupCountBits'(|max_bound[3:0]);
      group_q <= '0;
    end else if (advance) group_q <= group_q + GroupCountBits'(1);
  end

`ifdef OB4_FROZEN_C2
  // The legacy test and ASIC overlays price only the original selector.
  localparam bit Streaming = 1'b0;
  assign advance = group_done;
  assign clearing = 1'b0;
  openbpu4_fold_fetch fetch (
    .slot_i(group_q[0]),
`else
  localparam bit Streaming = 1'b1;
  assign advance = release_key;
  openbpu4_stream_fetch fetch (
    .group_i(group_q),
`endif
    .clk, .rst_n, .clear_i, .start_i,
    .q_base_i(desc_i[63:6]), .k_base_i(desc_i[127:70]),
    .q_live_i(start_i ? {|bounds[1], |bounds[0]} : {|bounds_q[1], |bounds_q[0]}),
    .h64_i(start_i ? desc_i[225] : h64_q), .groups_i(groups_q),
    .rd_valid_o, .rd_ready_i, .rd_o, .rsp_valid_i, .rsp_ready_o, .rsp_i,
    .q_wr_o(q_wr), .scale_wr_o(scale_wr), .weight_wr_o(weight_wr),
    .q_addr_o(q_addr), .q_slice_o(q_slice), .q_data_o(q_data),
    .key_rd_i(key_rd), .key_line_i(key_line),
    .key_data_o(key_data), .slot_ready_o(slot_ready), .release_i(release_key)
  );

  openbpu4_fold_score #(.STREAMING(Streaming)) scorer (
    .native_i, .native_beat_i, .native_data_o, .scan_i(fp4_owned_o),
    .clk, .rst_n, .clear_i,
    .q_wr_i(q_wr), .q_addr_i(q_addr), .q_slice_i(q_slice), .q_data_i(q_data),
    .scale_wr_i(scale_wr), .weight_wr_i(weight_wr),
    .start_i(group_start), .h64_i(h64_q), .group_i(group_q[GroupCountBits-2:0]), .bounds_i(bounds_q),
    .key_rd_o(key_rd), .key_line_o(key_line), .key_data_i(key_data),
    .release_o(release_key), .rank_valid_o(rank_valid), .rank_row_o(rank_row),
    .rank_id_o(rank_id), .rank_o(rank), .done_o(group_done),
    .fault_o, .fault_row_o, .fault_id_o, .fault_head_o,
    .issue_o(issue), .live_o(live), .chain_o(chain)
  );

`ifdef OB4_FROZEN_C2
  openbpu4_fold_select selector (
    .fp4_owned_o,
    .clk, .rst_n, .clear_i, .start_i,
    .k2048_i(desc_i[224]), .two_rows_i(desc_i[227]), .empty_i(max_bound == 0),
    .more_i(group_q < groups_q), .slot_ready_i(slot_ready),
    .group_start_o(group_start), .input_wait_o(input_wait), .merge_o(select_merge),
    .group_done_i(group_done),
`else
  // K prefetch is independent of heap clear. Wait at the consumer.
  // After release the next bank may start in any safe scale slot.
  logic overlap_q;
  wire opportunity = group_q < groups_q && !clearing && (!fp4_owned_o || chain);
  wire finish = start_i ? max_bound == 0 : group_done && !overlap_q && group_q == groups_q;
  assign group_start = opportunity && slot_ready;
  assign input_wait = opportunity && !slot_ready;
  assign select_merge = 1'b0;
  always_ff @(posedge clk) begin
    if (!rst_n || clear_i || start_i) begin
      fp4_owned_o <= 1'b0;
      overlap_q <= 1'b0;
    end else if (group_start) begin
      fp4_owned_o <= 1'b1;
      overlap_q <= fp4_owned_o;
    end else if (group_done) begin
      fp4_owned_o <= overlap_q;
      overlap_q <= 1'b0;
    end
  end

  openbpu4_stream_select selector (
    .clk, .rst_n, .clear_i, .start_i,
    .k2048_i(desc_i[224]), .two_rows_i(desc_i[227]),
    .bounds_i(start_i ? bounds : bounds_q),
    .finish_i(finish), .clearing_o(clearing),
`endif
    .rank_valid_i(rank_valid), .rank_row_i(rank_row),
    .rank_id_i(rank_id), .rank_i(rank), .word_valid_o(word_valid),
    .word_last_o(word_last), .word_o(word_data), .word_ready_i(word_ready)
  );

  // A single 64-byte assembler holds a complete line until transfer. The
  // next ID may enter on the transfer edge. B responses can arrive in any
  // order, so a successful retirement requires a drained per-tile count.
  logic [3:0] word_pos_q;
  logic [57:0] wr_line_q;
  logic [4:0] wr_pending_q;
  logic wr_fire, last_line_q, waiting_b_q;
  assign wr_addr_o = {wr_line_q, 6'b0};
  assign wr_fire = wr_valid_o && wr_ready_i;
  assign word_ready = !wr_valid_o || wr_ready_i;
  always_ff @(posedge clk) begin
    if (!rst_n || clear_i) begin
      busy_o <= 1'b0;
      wr_valid_o <= 1'b0;
      wr_pending_q <= '0;
    end else if (start_i) begin
      busy_o <= 1'b1;
      wr_line_q <= desc_i[191:134];
      word_pos_q <= '0;
      last_line_q <= 1'b0;
      waiting_b_q <= 1'b0;
    end else begin
      if (wr_fire) begin
        wr_valid_o <= 1'b0;
        wr_line_q <= wr_line_q + 58'd1;
        if (last_line_q) waiting_b_q <= 1'b1;
      end
      if (word_valid && word_ready) begin
        wr_data_o[{word_pos_q, 5'b0} +: 32] <= word_data;
        word_pos_q <= word_pos_q + 4'd1;
        if (word_pos_q == 4'd15) begin
          wr_valid_o <= 1'b1;
          last_line_q <= word_last;
        end
      end
      case ({wr_fire, wr_retire_i})
        2'b10: wr_pending_q <= wr_pending_q + 5'd1;
        2'b01: wr_pending_q <= wr_pending_q - 5'd1;
        default: ;
      endcase
      if (waiting_b_q && wr_retire_i && wr_pending_q == 5'd1) busy_o <= 1'b0;
    end
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n && !clear_i) begin
    if (start_i) assert (!busy_o && !wr_valid_o && wr_pending_q == 0);
    if (wr_retire_i) assert (busy_o && wr_pending_q != 0);
    if (word_valid && word_last) assert (word_pos_q == 4'd15);
    if (wr_valid_o) assert (busy_o && !rd_valid_o && group_q == groups_q);
    if (group_start) assert (group_q < groups_q && !group_done && slot_ready);
    if (rank_valid) assert (fp4_owned_o && {1'b0,rank_id} < bounds_q[rank_row]);
    if (group_done || release_key) assert (fp4_owned_o);
    if (group_start && fp4_owned_o) assert (chain);
    if (advance) assert (group_q < groups_q);
    assert (wr_pending_q <= 5'd16);
  end
`endif
endmodule
