// A short prefix publishes all of its IDs directly. Otherwise every
// heap slot is live. Pack two IDs into one half and sort in the same
// two banks, preserving the other row in the opposite half.
module openbpu4_order (
  input  logic clk, reset_i, start_i, k2048_i, row_i,
  input  logic [1:0] sort_i,
  input  logic [19:0] bound_i,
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
  logic [11:0] index_q, running_q;
  logic [1:0] pass_q;
  logic [10:0] dest_q;
  wire [11:0] limit = k2048_i ? 12'd2048 : 12'd512;
  wire [11:0] next_index = index_q + 12'd1;
  wire direct = !sort_i[row_i];
  // The largest possible ID is bound-1. The pass counter advances
  // after the last scatter too, selecting its destination for SEND.
  wire [1:0] last_pass = bound_i <= 20'd1024 ? 2'd1 :
                         bound_i <= 20'd32768 ? 2'd2 : 2'd3;
  wire src = row_i ^ pass_q[0];
  wire dst = !src;

  // The first sorted row packs every heap that will be needed. If row
  // zero was direct, row one still owns its original uncompressed bank.
  wire packed_already = row_i && sort_i[0];
  logic [1:0][39:0] packed_pair, active_pair;
  for (genvar b = 0; b < 2; b++) begin : g_pair
    wire [18:0] first = index_q == 12'd1 ? roots_i[b][18:0] : data_i[b][18:0];
    assign packed_pair[b] = {1'b0,data_i[b][69:51],1'b0,first};
    assign active_pair[b] = row_i ? data_i[b][90:51] : data_i[b][39:0];
  end

  // Count the first digit on the pack edge and the second on the next
  // read edge. Only a single digit must be kept across these edges.
  wire [4:0] first_bin = packed_already ? active_pair[1][4:0] : packed_pair[row_i][4:0];
  wire [4:0] second_bin = packed_already ? active_pair[1][24:20] : packed_pair[row_i][24:20];
  logic [4:0] second_q;
  wire [18:0] entry = index_q[0] ? active_pair[src][38:20] : active_pair[src][18:0];
  wire [39:0] updated = dest_q[0] ? {1'b0,entry,active_pair[dst][19:0]} :
                                     {active_pair[dst][39:20],1'b0,entry};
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
    if (state_q == COUNT) bin = index_q[0] ? first_bin : second_q;
    if (state_q == PREFIX) bin = index_q[4:0];
  end
  wire [11:0] bucket = hist[digit[0]][bin];
  wire [11:0] sum = bucket + (state_q == PREFIX ? running_q : 12'd1);
  wire increment = (state_q == COUNT && index_q != 0) || state_q == FETCH ||
                   (state_q == SCATTER && pass_q != last_pass);
  always_ff @(posedge clk) begin
    if (start_i && !direct) begin
      for (int d = 0; d < 32; d++) hist[0][d] <= '0;
    end else if (state_q == PREFIX) begin
      hist[0][bin] <= pass_q[0] ? 12'd0 : running_q;
      hist[1][bin] <= pass_q[0] ? running_q : 12'd0;
    end else if (increment) hist[digit[0]][bin] <= sum;
  end

  // The synchronous source output holds both IDs through two uses.
  // Read a new pair only when consuming the odd ID. The destination
  // still needs one read-modify-write per ID at arbitrary offsets.
  always_comb begin
    read_o = '0;
    write_o = '0;
    addr_o = '0;
    data_o = '0;
    case (state_q)
      COUNT: begin
        addr_o = {2{index_q[10:1]}};
        if (!index_q[0] && index_q < limit) read_o = {sort_i[1],!row_i};
        if (index_q[0] && !packed_already) begin
          write_o[0] = {1'b0,sort_i[0]};
          write_o[1] = {sort_i[1],1'b0};
          data_o = packed_pair;
        end
      end
      PREFIX: read_o[src] = last_bin;
      FETCH: begin
        read_o[dst] = 1'b1;
        addr_o[dst] = bucket[10:1];
      end
      SCATTER: begin
        read_o[src] = index_q[0] && next_index < limit;
        addr_o[src] = next_index[10:1];
        write_o[dst] = row_i ? 2'b10 : 2'b01;
        addr_o[dst] = dest_q[10:1];
        data_o[dst] = updated;
      end
      READ_ID: read_o[src] = 1'b1;
      SEND: begin
        read_o[src] = !direct && word_ready_i && index_q[0] && next_index < limit;
        addr_o[src] = next_index[10:1];
      end
      default: ;
    endcase
  end

  assign word_valid_o = state_q == SEND;
  assign row_last_o = word_valid_o && next_index == limit;
  assign word_o = !direct ? {13'd0,entry} :
                  index_q < bound_i[11:0] ? {20'd0,index_q} : 32'hffff_ffff;

  always_ff @(posedge clk) begin
    if (reset_i) state_q <= IDLE;
    else case (state_q)
      IDLE: if (start_i) begin
        index_q <= '0;
        running_q <= '0;
        pass_q <= '0;
        state_q <= direct ? SEND : COUNT;
      end
      COUNT: begin
        if (index_q[0]) second_q <= second_bin;
        if (index_q == limit) begin
          index_q <= '0;
          state_q <= PREFIX;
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
        if (next_index == limit) begin
          index_q <= '0;
          running_q <= '0;
          pass_q <= pass_q + 2'd1;
          state_q <= pass_q == last_pass ? READ_ID : PREFIX;
        end else begin
          index_q <= next_index;
          state_q <= FETCH;
        end
      end
      READ_ID: state_q <= SEND;
      SEND: if (word_ready_i) begin
        if (row_last_o) state_q <= IDLE;
        else index_q <= next_index;
      end
      default: state_q <= IDLE;
    endcase
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (!reset_i) begin
    if (start_i) assert (state_q == IDLE);
    for (int b = 0; b < 2; b++) begin
      assert (!(read_o[b] && |write_o[b]));
      if (state_q == COUNT && |write_o[b]) begin
        assert (index_q == 1 ? |roots_i[b] : |data_i[b][50:0]);
        assert (|data_i[b][101:51]);
      end
    end
    if (state_q == PREFIX && last_bin) assert (sum == limit);
    if (state_q == FETCH) assert (index_q < limit && bucket < limit);
    if (word_valid_o && direct) assert (!(|read_o || |write_o));
  end
`endif
endmodule
