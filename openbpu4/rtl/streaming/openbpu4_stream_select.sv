// Two rows share one iterative replace-min unit and reuse both banks for order.
// finish_i may coincide with the last rank or precede the end of clear.
// The final handshake transfers ownership of the last ID to the writer.
module openbpu4_stream_select (
  input  logic clk, rst_n, clear_i, start_i, k2048_i, two_rows_i, finish_i,
  input  logic [1:0][20:0] bounds_i,
  input  logic rank_valid_i, rank_row_i,
  input  logic [19:0] rank_id_i,
  input  logic [31:0] rank_i,
  output logic clearing_o, word_valid_o, word_last_o,
  output logic [31:0] word_o,
  input  logic word_ready_i
);
  typedef enum logic [1:0] {IDLE, SCAN, LAUNCH, PUBLISH} state_t;
  state_t state_q;
  logic closing_q, two_rows_q, k2048_q, row_q;
  wire reset = !rst_n || clear_i;

  // The engine holds the exclusive bounds through retirement. Short
  // prefixes still run the scorer for faults but all their IDs win.
  wire [20:0] budget = (start_i ? k2048_i : k2048_q) ? 21'd2048 : 21'd512;
  wire [1:0] sort = {bounds_i[1] > budget, bounds_i[0] > budget};
  wire enqueue = rank_valid_i && sort[rank_row_i];

  // The densest scorer offers a pair at p,p+1 every 64 clocks. At K2048
  // the two worst-case pops are p+2,p+26 with the final write at p+49.
  // Short sifts, masks, rejections and supply gaps only increase slack.
  logic queued_q, present_q;
  logic [52:0] buffer_q, head_q;
  logic available, unused_accepted, row_last;
  wire pop = present_q && available;
  wire load = queued_q && (!present_q || pop);
  always_ff @(posedge clk) begin
    if (reset || start_i) begin
      queued_q <= 1'b0;
      present_q <= 1'b0;
    end else begin
      queued_q <= enqueue || (queued_q && !load);
      present_q <= load || (present_q && !pop);
      if (enqueue) buffer_q <= {rank_row_i,rank_i,rank_id_i};
      if (load) head_q <= buffer_q;
    end
  end

  logic [1:0] read_heap;
  logic [1:0][1:0] write_heap;
  logic [1:0][9:0] addr;
  logic [1:0][39:0] packed_ids;
  logic [1:0][51:0] roots;
  logic [1:0][103:0] records;
  wire order_start = state_q == LAUNCH;
  assign word_last_o = row_last && (row_q || !two_rows_q);
  openbpu4_heap heap (
    .clk, .reset_i(reset), .start_i, .k2048_i(k2048_q), .enable_i(sort),
    .valid_i(present_q), .row_i(head_q[52]), .item_i(head_q[51:0]),
    .ready_o(available), .accepted_o(unused_accepted), .clearing_o,
    .read_i(read_heap), .write_i(write_heap), .addr_i(addr), .data_i(packed_ids),
    .roots_o(roots), .data_o(records)
  );
  openbpu4_order order_ids (
    .clk, .reset_i(reset), .start_i(order_start), .k2048_i(k2048_q),
    .sort_i(sort), .bound_i(bounds_i[row_q]),
    .row_i(row_q), .roots_i(roots), .data_i(records),
    .read_o(read_heap), .write_o(write_heap), .addr_o(addr), .data_o(packed_ids),
    .word_valid_o, .row_last_o(row_last), .word_o, .word_ready_i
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
        SCAN: if (closing_q && !queued_q && !present_q && available) state_q <= LAUNCH;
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
  wire accepted = unused_accepted;
  always_ff @(posedge clk) if (!reset) begin
    if (start_i) assert (state_q == IDLE);
    if (rank_valid_i) begin
      assert (state_q == SCAN && !closing_q && !clearing_o);
      assert ({1'b0,rank_id_i} < bounds_i[rank_row_i]);
      assert (!(queued_q && present_q) && (!rank_row_i || two_rows_q));
    end
    if (accepted) assert (pop);
    if (order_start) assert (available && !queued_q && !present_q);
    if (word_valid_o) assert (state_q == PUBLISH);
  end
`endif
endmodule
