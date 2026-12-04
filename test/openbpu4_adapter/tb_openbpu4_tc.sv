`default_nettype none

module tb_openbpu4_tc;
  typedef logic [31:0][31:0] warp_t;
  localparam logic [2:0] STORE = 3'd0, MMA = 3'd1, WAIT_OP = 3'd2, READ_OP = 3'd3,
                         SET = 3'd4, GET = 3'd5, LD16 = 3'd6, ST16 = 3'd7;
  localparam int A_BASE = 62464, B_BASE = 63488;
  localparam int A_SECOND = 0, B_SECOND = 1024;
  localparam logic [31:0] ACCUMULATE = 32'h8000_0000;

  bit clk;
  always #5 clk = !clk;
  logic rst_n, cta_clear, busy, req_valid, req_ready, rsp_valid, rsp_ready;
  logic [2:0] req_op;
  logic [31:0] req_mask;
  warp_t req_rs1, req_rs2, rsp_data;

  logic test_barrier_stall, test_smem_rsp_stall, test_window_ack_stall;
  openbpu4_tc dut (.*);

  int accepts, replies, completions, launches, window_beats, wait_stalls;
  int mma_stalls, smem_reads, smem_replies;
  int window_requests, store_beats, store_completions;
  always @(posedge clk) begin
    if (rst_n) begin
      if (launches != completions && !busy) $fatal(1, "CTA released with outstanding MMA");
      if (req_valid && req_ready) accepts++;
      if (rsp_valid && rsp_ready) replies++;
      if (dut.cmd_valid && dut.cmd_ready) launches++;
      if (dut.barrier_valid && dut.barrier_ready) completions++;
      if (dut.smem_read) smem_reads++;
      if (dut.smem_rsp_valid && dut.smem_rsp_ready) smem_replies++;
      if (req_valid && req_op == MMA && dut.backend_busy && !req_ready) mma_stalls++;
      if (dut.beat_valid && dut.u_backend.win_ld_beat_ready) window_beats++;
      if (dut.window_valid && dut.window_ready) window_requests++;
      if (dut.u_backend.win_st_beat_valid && dut.u_backend.win_st_beat_ready) store_beats++;
      if (dut.u_backend.win_st_done_valid && dut.u_backend.win_st_done_ready) store_completions++;
      if (req_valid && !req_ready && req_op == WAIT_OP) wait_stalls++;
    end
  end

  initial begin
    #250000;
    $fatal(1, "adapter test timeout, accepts=%0d replies=%0d", accepts, replies);
  end

  function automatic warp_t broadcast(input logic [31:0] value);
    return {32{value}};
  endfunction

  // Operand integers are exact in BF16. All expected sums are exact in FP32.
  function automatic logic [31:0] float_bits(input int value);
    int exponent, normalized;
    exponent = $clog2(value + 1) - 1;
    normalized = value << (23 - exponent);
    return {1'b0, 8'(127 + exponent), normalized[22:0]};
  endfunction

  function automatic int product(input int row, col, input bit second);
    return second ? (9 + col + 3 * ((row + 1) % 16)) : (1 + col + 3 * (row % 16));
  endfunction

  function automatic logic [31:0] signed_cell(input int row, value);
    logic [31:0] magnitude;
    magnitude = float_bits(value);
    return {(row >= 16), magnitude[30:0]};
  endfunction

  function automatic logic [15:0] operand(input bit is_b, input int row_or_col, k,
                                          input bit second);
    logic [31:0] magnitude;
    if (is_b) begin
      magnitude = float_bits((second ? 9 : 1) + row_or_col + 3 * k);
      return magnitude[31:16];
    end
    if (k != (row_or_col + (second ? 1 : 0)) % 16) return 16'd0;
    return (row_or_col >= 16) ? 16'hbf80 : 16'h3f80;
  endfunction

  // Drive on the falling edge and sample ready on the accepting rising edge.
  // Poison live dispatch inputs immediately afterwards to exercise capture.
  task automatic issue(input logic [2:0] op, input warp_t a, b,
                       input logic [31:0] mask = '1);
    req_valid = 1'b1;
    req_op = op;
    req_rs1 = a;
    req_rs2 = b;
    req_mask = mask;
    do @(posedge clk); while (!req_ready);
    @(negedge clk);
    req_valid = 1'b0;
    req_rs1 = '1;
    req_rs2 = '1;
    req_mask = '0;
  endtask

  task automatic receive(input warp_t expected, input int stall = 0);
    while (!rsp_valid) @(negedge clk);
    repeat (stall) begin
      if (!rsp_valid || rsp_data !== expected || !busy)
        $fatal(1, "stalled response changed (request %0d)", accepts);
      @(negedge clk);
    end
    for (int lane = 0; lane < 32; lane++)
      if (!rsp_valid || rsp_data[lane] !== expected[lane])
        $fatal(1, "request %0d lane %0d expected %h got %h",
               accepts, lane, expected[lane], rsp_data[lane]);
    rsp_ready = 1'b1;
    @(negedge clk);
    rsp_ready = 1'b0;
  endtask

  task automatic fill_operand(input bit is_b, input int base_addr, num_lines,
                              input bit second = 1'b0);
    warp_t words;
    int index, k;
    for (int line = 0; line < num_lines; line++) begin
      for (int lane = 0; lane < 32; lane++) begin
        index = 4 * line + lane / 8;
        k = 2 * (lane % 8);
        words[lane] = {operand(is_b, index, k + 1, second), operand(is_b, index, k, second)};
      end
      issue(STORE, broadcast(base_addr + 128 * line), words);
      receive('0, line % 3);
    end
  endtask

  task automatic read_tile(input int first_products, input bit accumulated);
    warp_t expected;
    int starting_beats;
    starting_beats = window_beats;
    for (int col = 0; col < 64; col++) begin
      for (int lane = 0; lane < 32; lane++)
        expected[lane] = signed_cell(lane, first_products * product(lane, col, 1'b0)
                                          + (accumulated ? product(lane, col, 1'b1) : 0));
      issue(READ_OP, broadcast(col), '0);
      receive(expected, col % 6);
      if (window_beats != starting_beats + 16 * (col + 1))
        $fatal(1, "window failed to drain");
    end
  endtask

  // Column 388 starts inside one tile and ends inside the adjacent tile.
  task automatic check_destinations();
    warp_t expected;
    int sum;
    fill_operand(1'b0, A_BASE, 8);
    fill_operand(1'b1, B_BASE, 16);
    fill_operand(1'b0, A_SECOND, 8, 1'b1);
    fill_operand(1'b1, B_SECOND, 16, 1'b1);

    issue(MMA, broadcast(A_BASE | (448 << 16)), broadcast(B_BASE));
    receive('0);
    issue(MMA, broadcast(A_BASE | (444 << 16)), broadcast(B_BASE | ACCUMULATE));
    receive('1); // Missing only the four columns immediately below 448.
    issue(READ_OP, broadcast(447), '0);
    receive('1);
    issue(MMA, broadcast(A_BASE | (452 << 16)), broadcast(B_BASE));
    receive('1);
    issue(MMA, broadcast(A_BASE | (1 << 16)), broadcast(B_BASE));
    receive('1);
    issue(MMA, broadcast(A_BASE | (1 << 25)), broadcast(B_BASE));
    receive('1);
    issue(MMA, broadcast((448 << 16) | 65408), broadcast(B_BASE));
    receive('1);
    issue(READ_OP, broadcast(512), '0);
    receive('1);
    if (launches != 6 || completions != 6) $fatal(1, "invalid MMA changed queue");

    test_barrier_stall = 1'b1;
    issue(MMA, broadcast(A_SECOND | (384 << 16)), broadcast(B_SECOND));
    receive('0);
    issue(MMA, broadcast(A_BASE | (388 << 16)), broadcast(B_BASE | ACCUMULATE));
    receive('0);
    if (launches != 8 || completions != 6) $fatal(1, "shifted accumulator was not queued");
    // Register staging is independent of both occupied MMA records.
    issue(SET, '0, broadcast(32'h1234_5678));
    receive('0);
    issue(GET, '0, '0);
    receive(broadcast(32'h1234_5678));
    if (completions != 6) $fatal(1, "staging waited for an MMA");
    test_barrier_stall = 1'b0;

    for (int col = 384; col < 512; col++) begin
      for (int lane = 0; lane < 32; lane++) begin
        sum = (col < 448) ? product(lane, col - 384, 1'b1) : product(lane, col - 448, 1'b0);
        if ((col >= 388) && (col < 452)) sum += product(lane, col - 388, 1'b0);
        expected[lane] = signed_cell(lane, sum);
      end
      issue(READ_OP, broadcast(col), '0);
      receive(expected);
    end
    issue(READ_OP, broadcast(383), '0);
    receive('1);
    if (busy) $fatal(1, "destination reads failed to drain");
    cta_clear = 1'b1;
    @(negedge clk);
    cta_clear = 1'b0;
    issue(READ_OP, broadcast(511), '0);
    receive('1);
    issue(MMA, broadcast(A_BASE | (388 << 16)), broadcast(B_BASE | ACCUMULATE));
    receive('1);
  endtask

  task automatic expect_stall(input logic [2:0] op, input int cycles);
    repeat (cycles) begin
      @(posedge clk);
      if (!req_valid || req_op != op || req_ready || !busy)
        $fatal(1, "op %0d must remain pending", op);
    end
    @(negedge clk);
  endtask

  function automatic logic [31:0] slot_word(input int lane, slot);
    // Include NaN payloads and negative zero to check raw 32-bit preservation.
    if (lane == 0 && slot == 0) return 32'h8000_0000;
    return 32'h7f80_0100 | (lane << 12) | slot;
  endfunction

  task automatic check_window();
    warp_t data, indices, expected;
    int requests_before, reads_before;
    requests_before = window_requests;
    reads_before = window_beats;
    issue(SET, broadcast(3), broadcast(32'hca11_ab1e));
    receive('0);
    issue(ST16, broadcast(1), '0);
    receive('1);
    if (busy || window_requests != requests_before) $fatal(1, "partial staging reserved TMEM");
    cta_clear = 1'b1;
    @(negedge clk);
    cta_clear = 1'b0;
    issue(GET, broadcast(3), '0);
    receive('1);
    for (int slot = 0; slot < 16; slot++) begin
      for (int lane = 0; lane < 32; lane++) data[lane] = slot_word(lane, slot);
      issue(SET, broadcast(slot), data);
      receive('0);
    end
    test_window_ack_stall = 1'b1;
    issue(ST16, broadcast(1), '0);
    while (store_beats < 16) @(negedge clk);
    repeat (8) begin
      @(negedge clk);
      if (!busy || rsp_valid || store_completions != 0)
        $fatal(1, "window store completed before write ACKs");
    end
    test_window_ack_stall = 1'b0;
    receive('0, 4);
    issue(ST16, broadcast(497), '0);
    receive('1);
    // A rejected transfer must preserve memory. Replace staging before reloading.
    issue(SET, '0, '0);
    receive('0);
    issue(ST16, broadcast(1), '0, 32'hffff_fffe);
    receive('1);
    issue(LD16, broadcast(1), '0);
    receive('0, 3);
    for (int offset = 0; offset < 16; offset++) begin
      for (int lane = 0; lane < 32; lane++) begin
        indices[lane] = (lane + offset) % 16;
        expected[lane] = slot_word(lane, indices[lane]);
      end
      issue(GET, indices, '0);
      receive(expected);
    end
    indices[0] = 32'h1000_0000;
    expected[0] = '1;
    issue(GET, indices, '0);
    receive(expected);

    // The adjacent unwritten cell is masked, while all initialized cells survive.
    issue(LD16, '0, '0);
    receive('0);
    issue(GET, '0, '0);
    receive('1);
    issue(GET, broadcast(1), '0);
    for (int lane = 0; lane < 32; lane++) expected[lane] = slot_word(lane, 0);
    receive(expected);
    issue(READ_OP, broadcast(17), '0);
    receive('1);

    issue(LD16, broadcast(497), '0);
    receive('1);
    issue(GET, broadcast(1), '0);
    receive('1);
    issue(ST16, broadcast(1), '0);
    receive('1);
    if (window_requests != requests_before + 3 || window_beats != reads_before + 32 ||
        store_beats != 16 || store_completions != 1)
      $fatal(1, "unexpected backend transactions for register window");

    // A window store can supply old C. A single missing column blocks accumulation.
    for (int lane = 0; lane < 32; lane++) data[lane] = signed_cell(lane, 2);
    for (int slot = 0; slot < 16; slot++) begin
      issue(SET, broadcast(slot), data);
      receive('0);
    end
    for (int base = 16; base < 64; base += 16) begin
      issue(ST16, broadcast(base), '0);
      receive('0);
    end
    issue(MMA, broadcast(A_BASE), broadcast(B_BASE | ACCUMULATE));
    receive('1); // The first unaligned store began at column 1.
    issue(ST16, '0, '0);
    receive('0);
    fill_operand(1'b0, A_BASE, 8);
    fill_operand(1'b1, B_BASE, 16);
    issue(MMA, broadcast(A_BASE), broadcast(B_BASE | ACCUMULATE));
    receive('0);
    issue(READ_OP, broadcast(63), '0);
    for (int lane = 0; lane < 32; lane++) expected[lane] = signed_cell(lane, 2 + product(lane, 63, 1'b0));
    receive(expected);
    if (launches != 9 || completions != 9 || store_beats != 80 || store_completions != 5)
      $fatal(1, "window-initialized accumulator failed to drain");
  endtask

  // Delay the selected response at the source before its first valid edge.
  task automatic delay_line(input bit is_b, input int cycles);
    logic [1023:0] held_line;
    vbw_pkg::vbw_smem_tag_t held_tag;
    int reads_before, replies_before;
    while (!dut.smem_rsp_valid_q || dut.smem_rsp_tag_q.is_b != is_b) @(negedge clk);
    test_smem_rsp_stall = 1'b1;
    held_line = dut.smem_rsp_data;
    held_tag = dut.smem_rsp_tag_q;
    reads_before = smem_reads;
    replies_before = smem_replies;
    repeat (cycles) begin
      @(negedge clk);
      if (smem_reads != reads_before || smem_replies != replies_before ||
          dut.smem_req_ready || !dut.smem_rsp_valid_q || dut.smem_rsp_data !== held_line ||
          dut.smem_rsp_tag_q !== held_tag)
        $fatal(1, "delayed operand was overwritten or consumed");
    end
    test_smem_rsp_stall = 1'b0;
  endtask

  initial begin
    warp_t divergent;
    test_barrier_stall = 1'b0;
    test_smem_rsp_stall = 1'b0;
    rst_n = 1'b0;
    test_window_ack_stall = 1'b0;
    cta_clear = 1'b0;
    req_valid = 1'b0;
    rsp_ready = 1'b0;
    repeat (3) @(negedge clk);
    rst_n = 1'b1;

    issue(WAIT_OP, '0, '0);
    receive('0);
    issue(READ_OP, '0, '0);
    receive('1);
    fill_operand(1'b0, A_BASE, 8);
    fill_operand(1'b1, B_BASE, 16);
    fill_operand(1'b0, A_SECOND, 8, 1'b1);
    fill_operand(1'b1, B_SECOND, 16, 1'b1);

    // Invalid stores alias valid data if the implementation truncates the address.
    issue(STORE, broadcast(B_BASE + 65536), '0);
    receive('1);
    issue(STORE, broadcast(B_BASE + 4), '0);
    receive('1);
    issue(STORE, broadcast(B_BASE), '0, 32'hffff_fffe);
    receive('1);
    divergent = broadcast(B_BASE);
    divergent[31] = B_BASE + 128;
    issue(STORE, divergent, '0);
    receive('1);
    issue(MMA, broadcast(A_BASE), divergent);
    receive('1);
    issue(MMA, broadcast(A_BASE), broadcast(B_BASE + 128));
    receive('1);
    issue(MMA, broadcast(A_BASE), broadcast(B_BASE | ACCUMULATE));
    receive('1);
    if (launches != 0) $fatal(1, "rejected MMA reached backend");

    test_barrier_stall = 1'b1;
    issue(MMA, broadcast(A_BASE), broadcast(B_BASE));
    if (!rsp_valid || completions != 0) $fatal(1, "launch status must precede completion");
    receive('0);
    // The first writer in this CTA initializes old C for the queued accumulator.
    fork
      begin
        issue(MMA, broadcast(A_SECOND), broadcast(B_SECOND | ACCUMULATE));
      end
      begin
        @(posedge clk);
        if (!req_ready || !dut.backend_busy || completions != 0)
          $fatal(1, "free second record failed to accept the accumulator");
      end
    join
    delay_line(1'b0, 7);
    delay_line(1'b1, 5);
    receive('0, 3);

    // A full queue retires on e. The held third request first transfers on e+1.
    fork
      begin
        issue(MMA, broadcast(A_BASE), broadcast(B_BASE | ACCUMULATE));
      end
      begin
        while (!dut.barrier_valid) @(negedge clk);
        expect_stall(MMA, 6);
        test_barrier_stall = 1'b0;
        @(posedge clk);
        if (!dut.barrier_valid || !dut.barrier_ready || req_ready)
          $fatal(1, "full queue reused a slot on the retirement edge");
        @(posedge clk);
        if (!req_valid || !req_ready || !dut.cmd_valid || !dut.cmd_ready)
          $fatal(1, "held third MMA missed first reusable slot");
      end
    join
    if (launches != 3) $fatal(1, "third descriptor never reached backend");
    receive('0);
    issue(WAIT_OP, '0, '0);
    if (completions != 3 || wait_stalls == 0) $fatal(1, "wait bypassed backend");
    receive('0, 4);
    read_tile(2, 1'b1);
    issue(READ_OP, broadcast(64), '0);
    receive('1);
    if (window_beats != 1024) $fatal(1, "invalid column opened a window");

    issue(MMA, broadcast(A_SECOND), broadcast(B_SECOND | ACCUMULATE | 32'h0001_0000));
    receive('1);
    divergent = broadcast(B_SECOND | ACCUMULATE);
    divergent[0] = B_SECOND;
    issue(MMA, broadcast(A_SECOND), divergent);
    receive('1);
    if (launches != 3) $fatal(1, "malformed descriptor reached backend");

    // The next overwrite must capture the old B line before a scratchpad store.
    test_smem_rsp_stall = 1'b1;
    issue(MMA, broadcast(A_BASE), broadcast(B_BASE));
    receive('0);
    fork
      begin
        issue(STORE, broadcast(B_BASE), '0);
      end
      begin
        expect_stall(STORE, 7);
        test_smem_rsp_stall = 1'b0;
      end
    join
    if (completions != 4) $fatal(1, "scratchpad store bypassed pending MMA");
    receive('0);
    read_tile(1, 1'b0);

    test_barrier_stall = 1'b1;
    issue(MMA, broadcast(A_SECOND), broadcast(B_SECOND | ACCUMULATE));
    while (!dut.barrier_valid) @(negedge clk);
    receive('0, 6);
    fork
      begin
        read_tile(1, 1'b1);
      end
      begin
        expect_stall(READ_OP, 5);
        if (completions != 4 || !dut.barrier_valid || window_beats != 2048)
          $fatal(1, "read opened a window before the last completion");
        test_barrier_stall = 1'b0;
      end
    join
    if (busy) $fatal(1, "idle CTA failed to release");
    cta_clear = 1'b1;
    @(negedge clk);
    cta_clear = 1'b0;
    issue(READ_OP, '0, '0);
    receive('1);
    issue(MMA, broadcast(A_SECOND), broadcast(B_SECOND | ACCUMULATE));
    receive('1);
    check_destinations();
    if (accepts != replies || launches != 8 || completions != 8 ||
        smem_reads != 192 || smem_replies != 192 || window_beats != 5120)
      $fatal(1, "transaction count mismatch");
    check_window();
    if (accepts != replies || busy) $fatal(1, "window response count or drain mismatch");
    $display("PASS adapter: %0d requests/replies, %0d MMA completions, 10272 MMA cells, 512 raw window words, %0d load beats, %0d store beats, %0d wait stall cycles, %0d full-queue stall cycles",
             replies, completions, window_beats, store_beats, wait_stalls, mma_stalls);
    $finish;
  end
endmodule

`default_nettype wire
