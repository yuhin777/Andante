// Two register roots share a replace-min pipeline. Level 1 is unary,
// levels 2..D are binary, for exactly 2**D slots per logical row.
// Compare unsigned {canonical FP32 rank, logical ID}. Zero denotes empty.
module openbpu4_heap (
  input  logic clk, reset_i, start_i, k2048_i,
  input  logic valid_i, row_i,
  input  logic [50:0] item_i,
  output logic ready_o, accepted_o, clearing_o,
  // After drain the sorter addresses one row as a linear array.
  input  logic order_row_i, read_i, write_i,
  input  logic [10:0] index_i,
  input  logic [18:0] id_i,
  output logic [50:0] record_o
);
  logic [50:0] roots_q [2];
  logic [9:0] clear_addr_q;
  logic phase_q, prior_q, prior_row_q;
  logic [10:0] returned_q;

  // Issue at t reads level i at t+2i-1 and writes at t+2i+2 (leaf
  // t+2i). The next same-row read at t+2i+3 sees the committed word.
  // A rejection consumes the issue phase but reserves no memory access.
  assign ready_o = !reset_i && !start_i && !clearing_o && !phase_q &&
                   !(prior_q && prior_row_q == row_i);
  assign accepted_o = valid_i && ready_o && item_i > roots_q[row_i];

  typedef struct packed {
    logic [9:0] path;
    logic [50:0] item;
  } request_t;
  request_t req_q [1:11], cmp_q [1:11];
  logic [11:1] visit_q, compare_q;
  logic [50:0] replacement [1:11], response [1:11];

  always_ff @(posedge clk) begin
    if (reset_i || start_i) begin
      clearing_o <= !reset_i && start_i;
      clear_addr_q <= '0;
      phase_q <= 1'b0;
      prior_q <= 1'b0;
      visit_q[1] <= 1'b0;
      roots_q[0] <= '0;
      roots_q[1] <= '0;
    end else if (clearing_o) begin
      clear_addr_q <= clear_addr_q + 10'd1;
      if (clear_addr_q == (k2048_i ? 10'd1023 : 10'd255)) clearing_o <= 1'b0;
    end else begin
      phase_q <= !phase_q;
      if (!phase_q) begin
        prior_q <= accepted_o;
        prior_row_q <= row_i;
      end
      visit_q[1] <= accepted_o;
      if (accepted_o) req_q[1] <= {9'd0,row_i,item_i};
      if (compare_q[1]) roots_q[cmp_q[1].path[0]] <= replacement[1];
      else if (write_i && index_i == 0) roots_q[order_row_i] <= {32'd0,id_i};
    end
    if (read_i) returned_q <= index_i;
  end

  always_comb begin
    record_o = roots_q[order_row_i];
    for (int i = 1; i <= 11; i++)
      if ((returned_q >> (i-1)) == 11'd1) record_o = response[i];
  end

  for (genvar i = 1; i <= 11; i++) begin : g_level
    // One pair per word. The address starts with the row bit followed
    // by the path to the parent. A write selects one child of the pair.
    localparam int W = i == 1 ? 1 : i-1;
    logic [50:0] left_q, right_q;
    wire side = i != 1 && right_q < left_q;
    wire [50:0] minimum = side ? right_q : left_q;
    wire descend = compare_q[i] && cmp_q[i].item > minimum;
    wire [10:0] child = i == 1 ? {1'b0,cmp_q[i].path} : {cmp_q[i].path,side};
    assign replacement[i] = descend ? minimum : cmp_q[i].item;
    assign response[i] = i == 1 || !returned_q[0] ? left_q : right_q;
    always_ff @(posedge clk) begin
      if (reset_i || start_i) compare_q[i] <= 1'b0;
      else compare_q[i] <= visit_q[i];
      if (visit_q[i]) cmp_q[i] <= req_q[i];
    end

    // A comparison returns the smaller item to its parent and passes
    // the larger one down. At the selected depth, commit locally.
    logic update;
    logic [10:0] destination;
    logic [50:0] value;
    if (i < 11) begin : g_next
      wire leaf = i == 9 && !k2048_i;
      always_ff @(posedge clk) begin
        if (reset_i || start_i) visit_q[i+1] <= 1'b0;
        else visit_q[i+1] <= descend && !leaf;
        if (descend && !leaf) req_q[i+1] <= {child[9:0],cmp_q[i].item};
      end
      assign update = leaf ? descend : compare_q[i+1];
      assign destination = leaf ? child : {1'b0,cmp_q[i+1].path};
      assign value = leaf ? cmp_q[i].item : replacement[i+1];
    end else begin : g_last
      assign update = descend;
      assign destination = child;
      assign value = cmp_q[i].item;
    end

    // Level i owns linear slots [2**(i-1), 2**i). During ordering the
    // address drops the leading one and the sibling bit. Level 1 has
    // only the row bit. All active levels clear in parallel.
    wire selected = (index_i >> (i-1)) == 11'd1;
    wire [W-1:0] linear = (W'(order_row_i) << (W-1)) |
                          (W'(index_i >> 1) & W'((1 << (W-1))-1));
    logic [W-1:0] addr;
    logic rd;
    localparam int HALVES = i == 1 ? 1 : 2;
    logic [HALVES-1:0] wr;
    logic [50:0] data;
    always_comb begin
      addr = visit_q[i] ? W'(req_q[i].path) : W'(i == 1 ? destination : destination >> 1);
      rd = visit_q[i];
      wr = HALVES'(update) << (i != 1 && destination[0]);
      data = value;
      if (clearing_o) begin
        addr = W'(clear_addr_q);
        wr = '0;
        if ((i <= 9 || k2048_i) && 11'(clear_addr_q) < (11'd1 << W))
          wr = '1;
        data = '0;
      end else if (selected && (read_i || write_i)) begin
        addr = linear;
        rd = read_i;
        wr = HALVES'(write_i) << (i != 1 && index_i[0]);
        data = {32'd0,id_i};
      end
    end

    logic [50:0] left [1 << W];
    always_ff @(posedge clk) begin
      if (rd) left_q <= left[addr];
      else if (wr[0]) left[addr] <= data;
    end
    if (i == 1) begin : g_unary
      assign right_q = '0;
    end else begin : g_binary
      logic [50:0] right [1 << W];
      always_ff @(posedge clk) begin
        if (rd) right_q <= right[addr];
        else if (wr[1]) right[addr] <= data;
      end
    end

`ifndef SYNTHESIS
    always_ff @(posedge clk) if (!reset_i && !start_i) begin
      assert (!(rd && |wr));
      assert (!(visit_q[i] && update));
      if (i > 9 && !k2048_i) assert (!rd && !(|wr));
    end
`endif
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (!reset_i) begin
    if (read_i || write_i) begin
      assert (!clearing_o && !(|visit_q) && !(|compare_q));
      assert (!valid_i && !(read_i && write_i));
      assert (k2048_i || index_i < 11'd512);
    end
  end
`endif
endmodule
