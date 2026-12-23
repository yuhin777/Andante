// Reuse the drained heap and one 1RW scratch for four stable LSD passes.
// Count all digits in one scan. Only the initial heap contains ranks.
// After pass zero ID 0 is a live value and no longer an empty marker.
module openbpu4_order (
  input  logic clk, reset_i, start_i, k2048_i,
  output logic read_o, write_o,
  output logic [10:0] index_o,
  output logic [18:0] id_o,
  input  logic [50:0] record_i,
  output logic word_valid_o, row_last_o,
  output logic [31:0] word_o,
  input  logic word_ready_i
);
  typedef enum logic [2:0] {IDLE, COUNT, PREFIX, FETCH, SCATTER, READ_ID, SEND} state_t;
  state_t state_q;
  logic [11:0] hist [4][32];
  logic [11:0] count_q, index_q, running_q;
  logic [4:0] column_q;
  logic [1:0] pass_q;
  logic [18:0] scratch [2048], scratch_q;

  wire [11:0] limit = k2048_i ? 12'd2048 : 12'd512;
  wire [11:0] extent = pass_q == 0 ? limit : count_q;
  wire keep = pass_q != 0 || (|record_i);
  // Zero-extend the top digit explicitly. Bit 19 of a live record is
  // the low bit of the rank and must never affect the ID order.
  wire [19:0] token = {1'b0,record_i[18:0]};
  wire [19:0] source = pass_q[0] ? {1'b0,scratch_q} : token;
  wire [4:0] digit = source[5*pass_q+:5];
  wire [11:0] destination = hist[pass_q][digit];
  assign read_o = (state_q == COUNT && index_q < limit) ||
                  (state_q == FETCH && !pass_q[0]) ||
                  (state_q == READ_ID && index_q < count_q);
  assign write_o = state_q == SCATTER && pass_q[0];
  assign index_o = write_o ? destination[10:0] : index_q[10:0];
  assign id_o = source[18:0];
  assign word_valid_o = state_q == SEND;
  assign row_last_o = word_valid_o && index_q + 12'd1 == limit;
  assign word_o = index_q < count_q ? {13'd0,record_i[18:0]} : 32'hffff_ffff;

  wire scratch_rd = state_q == FETCH && pass_q[0];
  wire scratch_wr = state_q == SCATTER && !pass_q[0] && keep;
  always_ff @(posedge clk) begin
    if (scratch_rd) scratch_q <= scratch[index_q[10:0]];
    else if (scratch_wr)
      scratch[destination[10:0]] <= source[18:0];
  end

  always_ff @(posedge clk) begin
    if (reset_i) state_q <= IDLE;
    else case (state_q)
      IDLE: if (start_i) begin
        count_q <= '0;
        index_q <= '0;
        column_q <= '0;
        running_q <= '0;
        pass_q <= '0;
        for (int p = 0; p < 4; p++)
          for (int d = 0; d < 32; d++) hist[p][d] <= '0;
        state_q <= COUNT;
      end
      COUNT: begin
        // At index K, process the last synchronous return, with no read.
        if (index_q != 0 && |record_i) begin
          count_q <= count_q + 12'd1;
          for (int p = 0; p < 4; p++)
            hist[p][token[5*p+:5]] <= hist[p][token[5*p+:5]] + 12'd1;
        end
        if (index_q == limit) begin
          index_q <= '0;
          state_q <= count_q == 0 && !(|record_i) ? READ_ID : PREFIX;
        end else index_q <= index_q + 12'd1;
      end
      PREFIX: begin
        hist[pass_q][column_q] <= running_q;
        running_q <= running_q + hist[pass_q][column_q];
        column_q <= column_q + 5'd1;
        if (column_q == 5'd31) state_q <= FETCH;
      end
      FETCH: state_q <= SCATTER;
      SCATTER: begin
        if (keep) hist[pass_q][digit] <= destination + 12'd1;
        if (index_q + 12'd1 == extent) begin
          index_q <= '0;
          running_q <= '0;
          pass_q <= pass_q + 2'd1;
          state_q <= pass_q == 2'd3 ? READ_ID : PREFIX;
        end else begin
          index_q <= index_q + 12'd1;
          state_q <= FETCH;
        end
      end
      READ_ID: state_q <= SEND;
      SEND: if (word_ready_i) begin
        if (row_last_o) state_q <= IDLE;
        else begin
          index_q <= index_q + 12'd1;
          state_q <= READ_ID;
        end
      end
      default: state_q <= IDLE;
    endcase
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (!reset_i) begin
    if (start_i) assert (state_q == IDLE);
    if (state_q == SCATTER && keep) assert (destination < count_q);
    if (state_q == FETCH) assert (index_q < extent && count_q <= limit);
  end
`endif
endmodule
