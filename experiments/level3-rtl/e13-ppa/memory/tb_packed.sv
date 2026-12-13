// Independent logical 2 x 17 key and 2 x 640 candidate reference arrays.
// Compare both visible words after each operation, including inactive lanes.
module tb_packed;
  logic clk, kr, kw, rslot, wslot;
  logic [4:0] ra, wa;
  logic [511:0] key_data;
  logic [1:0][511:0] key_out;
  logic cr, cw, lane, split;
  logic [9:0] addr;
  logic [50:0] candidate_data;
  logic [1:0][50:0] candidate_out;

  ob4_packed_keys keys (
    .clk, .re(kr), .we(kw), .rslot, .wslot, .ra, .wa, .wd(key_data), .rd(key_out)
  );
  ob4_packed_candidates candidates (
    .clk, .re(cr), .we(cw), .lane, .split, .addr, .wd(candidate_data), .rd(candidate_out)
  );

  logic [511:0] key_ref [2][17];
  logic [50:0] candidate_ref [2][640];
  logic [1:0][511:0] key_expected;
  logic [1:0][50:0] candidate_expected;
  logic [1:0] key_seen, candidate_seen;
  int unsigned random_state;
  int checks, holds, dual, equal_lines, splits, scalar, writes;

  // Flatten the logical slots at offset 17, independent of physical rows.
  // Candidate op 0, 1, 2 and 3 mean hold, read, write and split.
  task automatic step(input integer r, w, row, op, side);
    kr = r >= 0;
    kw = w >= 0;
    rslot = r >= 17;
    wslot = w >= 17;
    ra = 5'(r % 17);
    wa = 5'(w % 17);
    cr = op == 1 || op == 3;
    cw = op == 2;
    split = op == 3;
    lane = side[0];
    addr = 10'(row);
    for (int i = 0; i < 16; i++) begin
      random_state = random_state * 32'd1664525 + 32'd1013904223;
      key_data[i*32 +: 32] = random_state;
    end
    candidate_data = key_data[50:0] ^ key_data[511:461];

    if (kr && kw) begin
      if (rslot == wslot) $fatal(1, "invalid key access");
      dual++;
      if (ra == wa) equal_lines++;
    end
    if (kr) begin
      key_expected[rslot] = key_ref[rslot][ra];
      key_seen[rslot] = 1;
    end
    if (kw) key_ref[wslot][wa] = key_data;
    if (cw) begin
      candidate_ref[lane][row] = candidate_data;
      writes++;
    end
    if (cr) begin
      if (split) splits++;
      else scalar++;
      for (int i = 0; i < 2; i++) if (split || lane == i) begin
        candidate_expected[i] = candidate_ref[i][row];
        candidate_seen[i] = 1;
      end
    end
    #2 clk = 1;
    #10 clk = 0;
    #8;
    for (int i = 0; i < 2; i++) begin
      if (key_seen[i]) begin
        if (key_expected[i] !== key_out[i] || (^key_out[i]) === 1'bx)
          $fatal(1, "K mismatch check=%0d slot=%0d r=%0d w=%0d", checks, i, r, w);
        if (!kr || i != rslot) holds++;
        checks++;
      end
      if (candidate_seen[i]) begin
        if (candidate_expected[i] !== candidate_out[i] || (^candidate_out[i]) === 1'bx)
          $fatal(1, "candidate mismatch check=%0d lane=%0d row=%0d op=%0d", checks, i, row, op);
        if (!cr || (!split && i != lane)) holds++;
        checks++;
      end
    end
  endtask

  initial begin
    clk = 0;
    kr = 0;
    kw = 0;
    cr = 0;
    cw = 0;
    split = 0;
    if ($test$plusargs("reject")) begin
      ra = 0;
      wa = 0;
      rslot = 0;
      wslot = 0;
      lane = 0;
      addr = 0;
      if ($test$plusargs("reject_key")) begin kr = 1; kw = 1; end
      if ($test$plusargs("reject_pair")) begin cr = 1; cw = 1; end
      if ($test$plusargs("reject_krange")) begin kr = 1; ra = 17; end
      if ($test$plusargs("reject_crange")) begin cw = 1; addr = 640; end
      if ($test$plusargs("reject_split")) split = 1;
      #2 clk = 1;
      #10 $fatal(1, "expected assertion missed");
    end
    random_state = 32'haf35e947;
    key_seen = 0;
    candidate_seen = 0;
    checks = 0;
    holds = 0;
    dual = 0;
    equal_lines = 0;
    splits = 0;
    scalar = 0;
    writes = 0;

    // Fill both candidate halves before reading either and hit every row.
    for (int i = 0; i < 1280; i++) step(-1, i < 34 ? i : -1, i/2, 2, i%2);
    for (int r = 0; r < 640; r++) step(r % 34, -1, r, 3, r%2);

    // Both K directions and the Cartesian product of legal line indices.
    // Alternate scalar candidate reads between lanes and depth slices.
    for (int a = 0; a < 17; a++)
      for (int b = 0; b < 17; b++)
        for (int s = 0; s < 2; s++)
          step(17*s+a, 17*(1-s)+b, (17*a+b+320*s) % 640, 1, s);
    for (int i = 0; i < 1280; i++) begin
      int r;
      r = i/2;
      step(i%34, -1, r, 1, i%2);
      step(-1, i%34, r, 2, i%2);
      step(-1, -1, r, 0, i%2);
      step(-1, -1, (r+257)%640, 1, 1-i%2);
      step(i%34, -1, r, 3, i%2);
    end
    for (int r = 0; r < 640; r++) step(r % 34, -1, r, 3, 0);
    if (dual != 578 || equal_lines != 34 || holds == 0) $fatal(1, "missing coverage");
    $display("PASS packed checks=%0d holds=%0d K_dual=%0d K_equal_line=%0d splits=%0d scalar=%0d writes=%0d",
             checks, holds, dual, equal_lines, splits, scalar, writes);
    $finish;
  end
endmodule
