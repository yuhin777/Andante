// Each drained heap word holds two records. Compact them to a pair of
// {valid, ID} entries in one half, leaving the other half for the peer.
// Four stable LSD passes alternate banks without an extra scratch array.
module openbpu4_order (
  input  logic clk, reset_i, start_i, k2048_i, row_i,
  input  logic [1:0][50:0] roots_i,
  input  logic [1:0][101:0] data_i,
  output logic [1:0] read_o,
  output logic [1:0][1:0] write_o,
  output logic [1:0][9:0] addr_o,
  output logic [1:0][39:0] data_o,
  output logic word_valid_o, row_last_o,
  output logic [31:0] word_o,
  input  logic word_ready_i
);
  typedef enum logic [2:0] {IDLE, COUNT, PREFIX, FETCH, SCATTER, READ_ID, SEND} state_t;
  state_t state_q;
  logic [11:0] count_q, index_q, running_q;
  logic [1:0] pass_q;
  logic [10:0] dest_q;
  wire [11:0] limit = k2048_i ? 12'd2048 : 12'd512;
  wire [11:0] extent = pass_q == 0 ? limit : count_q;
  wire [11:0] next_index = index_q + 12'd1;

  // Row 0 packs both banks before using the low half of bank 1. Row 1
  // later scans the preserved high half of bank 1. The root replaces the
  // unused low record at address zero. A live ID zero retains its valid bit.
  function automatic logic [19:0] compact(input logic [50:0] record);
    return {|record,record[18:0]};
  endfunction
  logic [1:0][39:0] packed_pair, active_pair;
  for (genvar b = 0; b < 2; b++) begin : g_pair
    wire [50:0] first = index_q == 12'd1 ? roots_i[b] : data_i[b][50:0];
    assign packed_pair[b] = {compact(data_i[b][101:51]),compact(first)};
    assign active_pair[b] = row_i ? data_i[b][90:51] : data_i[b][39:0];
  end

  // COUNT reads on even edges and packs on odd edges. Count the first
  // entry on the pack edge and retain just the second entry's first digit
  // and valid bit for the next read edge. The final count has no read.
  wire [5:0] first_bin = row_i ? {active_pair[1][19],active_pair[1][4:0]} :
                                 {packed_pair[0][19],packed_pair[0][4:0]};
  wire [5:0] second_bin = row_i ? {active_pair[1][39],active_pair[1][24:20]} :
                                  {packed_pair[0][39],packed_pair[0][24:20]};
  logic [5:0] second_q;
  wire [5:0] counted = index_q[0] ? first_bin : second_q;
  wire count_live = index_q != 0 && counted[5];
  wire src = row_i ^ pass_q[0];
  wire dst = !src;
  wire [19:0] entry = index_q[0] ? active_pair[src][39:20] : active_pair[src][19:0];
  wire [39:0] updated = dest_q[0] ? {entry,active_pair[dst][19:0]} :
                                     {active_pair[dst][39:20],entry};
  wire last_bin = index_q[4:0] == 5'd31;

  // FETCH increments the current destination offset. SCATTER counts the
  // next digit of the same held source. Each PREFIX edge simultaneously
  // clears one bin of the bank that will collect the next histogram.
  logic [11:0] hist [2][32];
  wire [1:0] digit = pass_q + 2'(state_q == SCATTER);
  logic [4:0] bin;
  always_comb begin
    case (digit)
      2'd0: bin = entry[4:0];
      2'd1: bin = entry[9:5];
      2'd2: bin = entry[14:10];
      default: bin = {1'b0,entry[18:15]};
    endcase
    if (state_q == COUNT) bin = counted[4:0];
    if (state_q == PREFIX) bin = index_q[4:0];
  end
  wire [11:0] bucket = hist[digit[0]][bin];
  wire [11:0] sum = bucket + (state_q == PREFIX ? running_q : 12'd1);
  wire increment = (state_q == COUNT && count_live) ||
                   (entry[19] && (state_q == FETCH ||
                                  (state_q == SCATTER && pass_q != 2'd3)));
  always_ff @(posedge clk) begin
    if (start_i) begin
      for (int d = 0; d < 32; d++) hist[0][d] <= '0;
    end else if (state_q == PREFIX) begin
      hist[0][bin] <= pass_q[0] ? 12'd0 : running_q;
      hist[1][bin] <= pass_q[0] ? running_q : 12'd0;
    end else if (increment) hist[digit[0]][bin] <= sum;
  end

  // Prime the first source at the end of PREFIX. The two banks have
  // independent 1RW ports. Fetch the destination pair, then write the
  // updated half while reading the next source. A later update to the
  // adjacent ID sees the first write on its very next read edge.
  always_comb begin
    read_o = '0;
    write_o = '0;
    addr_o = '0;
    data_o = '0;
    case (state_q)
      COUNT: begin
        addr_o = {2{index_q[10:1]}};
        if (!index_q[0] && index_q < limit) read_o = row_i ? 2'b10 : 2'b11;
        if (index_q[0] && !row_i) begin
          write_o[0] = 2'b01;
          write_o[1] = 2'b10;
          data_o = packed_pair;
        end
      end
      PREFIX: read_o[src] = last_bin;
      FETCH: begin
        read_o[dst] = entry[19];
        addr_o[dst] = bucket[10:1];
      end
      SCATTER: begin
        read_o[src] = next_index < extent;
        addr_o[src] = next_index[10:1];
        if (entry[19]) write_o[dst] = row_i ? 2'b10 : 2'b01;
        addr_o[dst] = dest_q[10:1];
        data_o[dst] = updated;
      end
      READ_ID: begin
        read_o[row_i] = index_q < count_q;
        addr_o[row_i] = index_q[10:1];
      end
      default: ;
    endcase
  end

  assign word_valid_o = state_q == SEND;
  assign row_last_o = word_valid_o && next_index == limit;
  assign word_o = index_q < count_q ? {13'd0,entry[18:0]} : 32'hffff_ffff;

  always_ff @(posedge clk) begin
    if (reset_i) state_q <= IDLE;
    else case (state_q)
      IDLE: if (start_i) begin
        count_q <= '0;
        index_q <= '0;
        running_q <= '0;
        pass_q <= '0;
        state_q <= COUNT;
      end
      COUNT: begin
        if (index_q[0]) second_q <= second_bin;
        if (count_live) count_q <= count_q + 12'd1;
        if (index_q == limit) begin
          index_q <= '0;
          state_q <= count_q == 0 && !count_live ? READ_ID : PREFIX;
        end else index_q <= next_index;
      end
      PREFIX: begin
        running_q <= sum;
        index_q <= last_bin ? 12'd0 : next_index;
        if (last_bin) state_q <= FETCH;
      end
      FETCH: begin
        dest_q <= bucket[10:0];
        state_q <= SCATTER;
      end
      SCATTER: begin
        if (next_index == extent) begin
          index_q <= '0;
          running_q <= '0;
          pass_q <= pass_q + 2'd1;
          state_q <= pass_q == 2'd3 ? READ_ID : PREFIX;
        end else begin
          index_q <= next_index;
          state_q <= FETCH;
        end
      end
      READ_ID: state_q <= SEND;
      SEND: if (word_ready_i) begin
        if (row_last_o) state_q <= IDLE;
        else begin
          index_q <= next_index;
          state_q <= READ_ID;
        end
      end
      default: state_q <= IDLE;
    endcase
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (!reset_i) begin
    if (start_i) assert (state_q == IDLE);
    for (int b = 0; b < 2; b++) assert (!(read_o[b] && |write_o[b]));
    if (state_q == PREFIX && last_bin) assert (sum == count_q);
    if (state_q == FETCH) begin
      assert (index_q < extent && count_q <= limit);
      assert (pass_q == 0 || entry[19]);
      if (entry[19]) assert (bucket < count_q);
    end
    if (word_valid_o && index_q < count_q) assert (entry[19]);
  end
`endif
endmodule
