// Byte-level scoreboard for one logical bank, including disabled-read hold.
module tb_bank #(
  parameter int WORDS = 256, WIDTH = 128,
  localparam int AW = $clog2(WORDS),
  localparam int BYTES = (WIDTH + 7) / 8
);
  logic clk, re, we;
  logic [AW-1:0] ra, wa;
  logic [WIDTH-1:0] wd, rd, expected;
  logic [BYTES-1:0] mask;
  logic [WIDTH-1:0] reference [WORDS];
  int unsigned random_state;
  int checks, simultaneous, holds;

  ob4_sky130_bank #(.WORDS(WORDS), .WIDTH(WIDTH)) dut (.*);

  task automatic step(input integer r, w, input logic [BYTES-1:0] byte_mask);
    re = r >= 0;
    we = w >= 0;
    ra = AW'(r);
    wa = AW'(w);
    mask = byte_mask;
    for (int i = 0; i < WIDTH; i += 32) begin
      random_state = random_state * 32'd1664525 + 32'd1013904223;
      wd = WIDTH'((wd << 32) | WIDTH'(random_state));
    end
    if (re && we) begin
      if (r == w) $fatal(1, "invalid stimulus");
      simultaneous++;
    end
    if (re) expected = reference[r];
    if (we) begin
      for (int i = 0; i < WIDTH; i++)
        if (mask[i/8]) reference[w][i] = wd[i];
    end
    #2 clk = 1;
    #10 clk = 0;
    // Check in the sampling window before the next rising edge.
    #8;
    if (checks != 0 || re) begin
      if (rd !== expected || (^rd) === 1'bx)
        $fatal(1, "mismatch after %0d checks r=%0d w=%0d mask=%h expected=%h actual=%h",
               checks, r, w, mask, expected, rd);
      checks++;
      if (!re) holds++;
    end
  endtask

  initial begin
    clk = 0;
    wd = '0;
    random_state = 32'h9e3779b9;
    checks = 0;
    simultaneous = 0;
    holds = 0;
    for (int i = 0; i < WORDS; i++) step(-1, i, '1);
    for (int i = 0; i < WORDS; i++) step(i, -1, '0);
    for (int i = 0; i < BYTES; i++) begin
      // Write to the address of a previous read and preserve the old output.
      step(i % WORDS, -1, '0);
      step(-1, i % WORDS, BYTES'(1) << i);
      step(-1, -1, '0);
      step(i % WORDS, -1, '0);
    end
    for (int i = 0; i < 2048; i++) begin
      int r, w;
      logic [BYTES-1:0] enables;
      r = int'(random_state % WORDS);
      w = (r + 1 + i % (WORDS-1)) % WORDS;
      for (int j = 0; j < BYTES; j++) enables[j] = random_state[j % 32] ^ i[0];
      step(i % 5 == 0 ? -1 : r, i % 7 == 0 ? -1 : w, enables);
    end
    for (int i = 0; i < WORDS; i++) step(i, -1, '0);
    if (simultaneous == 0 || holds == 0) $fatal(1, "missing coverage");
    $display("PASS words=%0d bits=%0d checks=%0d simultaneous=%0d holds=%0d",
             WORDS, WIDTH, checks, simultaneous, holds);
    $finish;
  end
endmodule
