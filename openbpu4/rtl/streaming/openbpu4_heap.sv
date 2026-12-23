// Each row has a register root and one synchronous sibling bank. Slot 0
// is unused during selection. Slot 1 is the root's only child, then slots
// 2*i and 2*i+1 are siblings. Zero is below every canonical FP32 rank.
module openbpu4_heap (
  input  logic clk, reset_i, start_i, k2048_i,
  input  logic valid_i, row_i,
  input  logic [50:0] item_i,
  output logic ready_o, accepted_o, clearing_o,
  // After drain the publisher owns both banks, including spare slot 0.
  input  logic [1:0] read_i,
  input  logic [1:0][1:0] write_i,
  input  logic [1:0][9:0] addr_i,
  input  logic [1:0][39:0] data_i,
  output logic [1:0][50:0] roots_o,
  output logic [1:0][101:0] data_o
);
  logic [9:0] clear_addr_q;
  logic [4:0] step_q;
  logic owner_q, moving_q;
  logic [10:0] hole_q;
  logic [50:0] item_q;

  // Accept at t. Odd steps read a pair, even steps fill the parent
  // hole. The last odd step commits the carried item to a leaf. Keep
  // the reservation if it settled early, suppressing unused accesses.
  wire busy = step_q != 0;
  wire leaf = step_q == (k2048_i ? 5'd23 : 5'd19);
  wire visit = busy && moving_q && !leaf;
  wire unary = step_q == 5'd2;
  wire [50:0] left = data_o[owner_q][50:0];
  wire [50:0] right = data_o[owner_q][101:51];
  wire side = unary || right < left;
  wire [50:0] child = side ? right : left;
  wire descend = item_q > child;
  wire [50:0] fill = descend && !leaf ? child : item_q;
  assign ready_o = !reset_i && !start_i && !clearing_o && !busy;
  assign accepted_o = ready_o && valid_i && item_i > roots_o[row_i];

  always_ff @(posedge clk) begin
    if (reset_i || start_i) begin
      clearing_o <= !reset_i && start_i;
      clear_addr_q <= '0;
      step_q <= '0;
      roots_o <= '0;
    end else if (clearing_o) begin
      clear_addr_q <= clear_addr_q + 10'd1;
      if (clear_addr_q == (k2048_i ? 10'd1023 : 10'd255)) clearing_o <= 1'b0;
    end else if (accepted_o) begin
      owner_q <= row_i;
      item_q <= item_i;
      hole_q <= '0;
      moving_q <= 1'b1;
      step_q <= 5'd1;
    end else if (busy) begin
      step_q <= leaf ? '0 : step_q + 5'd1;
      if (moving_q && !step_q[0]) begin
        if (unary) roots_o[owner_q] <= fill;
        moving_q <= descend;
        hole_q <= {hole_q[9:0],side};
      end
    end
  end

  for (genvar b = 0; b < 2; b++) begin : g_bank
    logic read;
    logic [1:0] write;
    logic [9:0] addr;
    logic [50:0] data;
    always_comb begin
      read = read_i[b];
      write = write_i[b];
      addr = addr_i[b];
      data = {11'd0,data_i[b]};
      if (clearing_o) begin
        read = 1'b0;
        write = 2'b11;
        addr = clear_addr_q;
        data = '0;
      end else if (busy && owner_q == 1'(b)) begin
        read = visit && step_q[0];
        write = '0;
        if (moving_q && !unary && (!step_q[0] || leaf))
          write = hole_q[0] ? 2'b10 : 2'b01;
        addr = read ? hole_q[9:0] : hole_q[10:1];
        data = fill;
      end
    end

    logic [101:0] mem [1024];
    always_ff @(posedge clk) begin
      if (read) data_o[b] <= mem[addr];
      if (write[0]) mem[addr][50:0] <= data;
      if (write[1]) mem[addr][101:51] <= data;
    end
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (!reset_i && !start_i) begin
    if (accepted_o) assert (item_i != '0);
    if (visit && step_q[0]) assert (hole_q < (k2048_i ? 11'd1024 : 11'd256));
    if (leaf && moving_q) assert (hole_q >= (k2048_i ? 11'd1024 : 11'd256));
    if (|read_i || |write_i) assert (!busy && !clearing_o && !valid_i);
    for (int b = 0; b < 2; b++) assert (!(read_i[b] && |write_i[b]));
  end
`endif
endmodule
