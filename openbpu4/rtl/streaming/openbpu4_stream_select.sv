// Two rows, one replace-min pipeline and one shared ordering scratch.
// finish_i may coincide with the last rank or precede the end of clear.
// The final handshake transfers ownership of the last ID to the writer.
module openbpu4_stream_select (
  input  logic clk, rst_n, clear_i, start_i, k2048_i, two_rows_i, finish_i,
  input  logic rank_valid_i, rank_row_i,
  input  logic [18:0] rank_id_i,
  input  logic [31:0] rank_i,
  output logic clearing_o, word_valid_o, word_last_o,
  output logic [31:0] word_o,
  input  logic word_ready_i
);
  typedef enum logic [1:0] {IDLE, SCAN, LAUNCH, PUBLISH} state_t;
  state_t state_q;
  logic closing_q, two_rows_q, k2048_q, row_q;
  wire reset = !rst_n || clear_i;

  // C2 offers two adjacent ranks for one row at most once per 64 clocks.
  // Even with the same-row guard both have popped within seven clocks.
  // A two-entry FIFO suffices, including a credit held on its pop edge.
  logic queued_q, present_q;
  logic [51:0] buffer_q, head_q;
  logic available, accepted;
  wire pop = present_q && available;
  wire load = queued_q && (!present_q || pop);
  always_ff @(posedge clk) begin
    if (reset || start_i) begin
      queued_q <= 1'b0;
      present_q <= 1'b0;
    end else begin
      queued_q <= rank_valid_i || (queued_q && !load);
      present_q <= load || (present_q && !pop);
      if (rank_valid_i) buffer_q <= {rank_row_i,rank_i,rank_id_i};
      if (load) head_q <= buffer_q;
    end
  end

  // Each accepted replacement reserves through the leaf write, even if
  // it settles earlier. Rejected scores leave the drain edge unchanged.
  logic [4:0] drain_q;
  wire busy = clearing_o || drain_q != 0;
  always_ff @(posedge clk) begin
    if (reset || start_i) drain_q <= '0;
    else if (accepted) drain_q <= k2048_q ? 5'd22 : 5'd18;
    else if (drain_q != 0) drain_q <= drain_q - 5'd1;
  end

  logic read_heap, write_heap, row_last;
  logic [10:0] index;
  logic [18:0] id;
  logic [50:0] record;
  wire order_start = state_q == LAUNCH;
  assign word_last_o = row_last && (row_q || !two_rows_q);
  openbpu4_heap heap (
    .clk, .reset_i(reset), .start_i, .k2048_i(k2048_q),
    .valid_i(present_q), .row_i(head_q[51]), .item_i(head_q[50:0]),
    .ready_o(available), .accepted_o(accepted), .clearing_o,
    .order_row_i(row_q), .read_i(read_heap), .write_i(write_heap),
    .index_i(index), .id_i(id), .record_o(record)
  );
  openbpu4_order order_ids (
    .clk, .reset_i(reset), .start_i(order_start), .k2048_i(k2048_q),
    .read_o(read_heap), .write_o(write_heap), .index_o(index), .id_o(id),
    .record_i(record), .word_valid_o, .row_last_o(row_last), .word_o, .word_ready_i
  );

  always_ff @(posedge clk) begin
    if (reset) state_q <= IDLE;
    else if (start_i) begin
      state_q <= SCAN;
      k2048_q <= k2048_i;
      two_rows_q <= two_rows_i;
      closing_q <= finish_i;
      row_q <= 1'b0;
    end else begin
      if (finish_i) closing_q <= 1'b1;
      case (state_q)
        SCAN: if (closing_q && !queued_q && !present_q && !busy) state_q <= LAUNCH;
        LAUNCH: state_q <= PUBLISH;
        PUBLISH: if (row_last && word_ready_i) begin
          // With closing_q still set, SCAN supplies the row handoff edge.
          state_q <= word_last_o ? IDLE : SCAN;
          row_q <= 1'b1;
        end
        default: state_q <= IDLE;
      endcase
    end
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (!reset) begin
    if (start_i) assert (state_q == IDLE);
    if (rank_valid_i) begin
      assert (state_q == SCAN && !closing_q && !clearing_o);
      assert (!(queued_q && present_q) && (!rank_row_i || two_rows_q));
    end
    if (accepted) assert (pop);
    if (order_start) assert (!busy && !queued_q && !present_q);
    if (word_valid_o) assert (state_q == PUBLISH);
  end
`endif
endmodule
