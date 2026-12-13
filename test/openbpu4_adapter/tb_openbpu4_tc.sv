`default_nettype none

module tb_openbpu4_tc;
  typedef logic [31:0][31:0] warp_t;
  localparam logic [3:0] STORE = 4'd0, MMA = 4'd1, WAIT_OP = 4'd2, READ_OP = 4'd3,
                         TMA_DESC = 4'd4, TMA_ISSUE = 4'd5, LD16 = 4'd6, ST16 = 4'd7,
                         COPY = 4'd8, WAIT_COPY = 4'd9, EXPECT_OP = 4'd10,
                         ARRIVE = 4'd11, BIND = 4'd12, TEST_OP = 4'd13,
                         PHASE_WAIT = 4'd14;
  localparam int A_BASE = 62464, B_BASE = 63488;
  localparam int A_SECOND = 0, B_SECOND = 1024;
  localparam logic [31:0] ACCUMULATE = 32'h8000_0000, A_TMEM = 32'h2000_0000;

  bit clk;
  always #5 clk = !clk;
  logic rst_n, cta_clear, busy, req_valid, req_ready, rsp_valid, rsp_ready;
  logic [3:0] warp_waiting;
  logic [3:0] req_op;
  logic [1:0] req_wid;
  logic [31:0] req_mask;
  warp_t req_rs1, req_rs2, rsp_data;
  logic freg_wr_valid;
  logic [1:0] freg_wr_wid;
  logic [3:0] freg_wr_addr;
  logic [31:0] freg_wr_mask;
  warp_t freg_wr_data;
  logic freg_rd_en;
  logic [1:0] freg_rd_wid;
  logic [3:0] freg_rd_addr;
  warp_t freg_rd_data;

  warp_t fregs [4][16];
  logic tb_freg_wr_en;
  logic [1:0] tb_freg_wr_wid;
  logic [3:0] tb_freg_wr_addr;
  warp_t tb_freg_wr_data;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      freg_rd_data <= '0;
      for (int w = 0; w < 4; w++) begin
        for (int r = 0; r < 16; r++) fregs[w][r] <= '0;
      end
    end else begin
      if (freg_rd_en) freg_rd_data <= fregs[freg_rd_wid][freg_rd_addr];
      if (freg_wr_valid) begin
        for (int l = 0; l < 32; l++) begin
          if (freg_wr_mask[l]) fregs[freg_wr_wid][freg_wr_addr][l] <= freg_wr_data[l];
        end
      end else if (tb_freg_wr_en) begin
        fregs[tb_freg_wr_wid][tb_freg_wr_addr] <= tb_freg_wr_data;
      end
    end
  end

  logic test_barrier_stall, test_smem_rsp_stall, test_window_ack_stall;
  logic dma_req_valid, dma_req_ready, dma_rsp_valid, dma_rsp_ready, dma_rsp_last;
  logic [31:0] dma_req_addr;
  logic [63:0] dma_rsp_data;
  int copy_launches, copy_finishes, copy_lines;
  int simultaneous_credits;
  openbpu4_tc dut (.*);
  vbw_pkg::vbw_tc_rd_tag_t [vbw_pkg::TMEM_BANKS-1:0] read_tags;
  vbw_pkg::vbw_tc_wr_tag_t [vbw_pkg::TMEM_BANKS-1:0] ack_tags;
  assign read_tags = dut.u_backend.tc_rd_req_tag;
  assign ack_tags = dut.u_backend.tc_wr_ack_tag;

  int accepts, replies, completions, launches, window_beats, wait_stalls;
  int mma_stalls, smem_reads, smem_replies;
  int window_requests, store_beats, store_completions;
  int test_stage;
  int warp2_wait_cycles;
  bit bg_tma_req, bg_tma_done;
  logic [31:0] bg_tma_gbase;
  int bg_tma_lbase, bg_tma_lines, bg_tma_loff;
  bit bg_tma_second;
  always @(posedge clk) begin
    if (rst_n) begin
      if (launches != completions && !busy) $fatal(1, "CTA released with outstanding MMA");
      if (copy_launches != copy_finishes && !busy) $fatal(1, "CTA released with outstanding COPY");
      if ((|warp_waiting) && !busy) $fatal(1, "CTA idle while warp waiting");
      if (freg_wr_valid && tb_freg_wr_en) $fatal(1, "testbench fregs write collided with DUT");
      if (dut.copy_start) copy_launches++;
      if (dut.copy_done) copy_finishes++;
      if (dut.copy_write) copy_lines++;
      if (dut.mma_credit[3] && dut.copy_credit == dut.mma_credit) simultaneous_credits++;
      if (req_valid && req_ready) accepts++;
      if (rsp_valid && rsp_ready) replies++;
      if (dut.cmd_valid && dut.cmd_ready) launches++;
      if (dut.barrier_valid && dut.barrier_ready) completions++;
      if (dut.smem_read) smem_reads++;
      if (dut.smem_rsp_valid && dut.smem_rsp_ready) smem_replies++;
      if (req_valid && req_op == MMA && !dut.cmd_ready && !req_ready) mma_stalls++;
      if (dut.beat_valid && dut.u_backend.win_ld_beat_ready) window_beats++;
      if (dut.window_valid && dut.window_ready) window_requests++;
      if (dut.u_backend.win_st_beat_valid && dut.u_backend.win_st_beat_ready) store_beats++;
      if (dut.u_backend.win_st_done_valid && dut.u_backend.win_st_done_ready) store_completions++;
      if (req_valid && !req_ready && req_op == WAIT_OP) wait_stalls++;
      if (warp_waiting[2]) warp2_wait_cycles++;
    end
  end

  initial begin
    #500000;
    $fatal(1, "adapter test timeout stage=%0d accepts=%0d replies=%0d req_v=%b req_r=%b rsp_v=%b busy=%b copy_busy=%b warp_wait=%b bg_req=%b bg_done=%b",
           test_stage, accepts, replies, req_valid, req_ready, rsp_valid, busy, dut.copy_busy, warp_waiting, bg_tma_req, bg_tma_done);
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
  task automatic issue(input logic [3:0] op, input warp_t a, b,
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

  task automatic write_freg(input logic [1:0] wid, input logic [3:0] addr, input warp_t data);
    if (freg_wr_valid) $fatal(1, "write_freg collided with active freg_wr_valid");
    tb_freg_wr_en = 1'b1;
    tb_freg_wr_wid = wid;
    tb_freg_wr_addr = addr;
    tb_freg_wr_data = data;
    @(posedge clk);
    @(negedge clk);
    tb_freg_wr_en = 1'b0;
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
    // Non-TMEM descriptor and phase operations remain independent of occupied MMA records.
    issue(TMA_DESC, broadcast(32'h1000_0000), broadcast((32'd48 << 15) | (32'd24 << 5) | 32'd0));
    receive('0);
    issue(TEST_OP, broadcast(0), broadcast(0));
    receive('0);
    if (completions != 6) $fatal(1, "overlapping operations waited for an MMA");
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

  task automatic expect_stall(input logic [3:0] op, input int cycles);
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
    warp_t data, expected, divergent;
    int requests_before, reads_before;
    requests_before = window_requests;
    reads_before = window_beats;
    write_freg(req_wid, 4'd3, broadcast(32'hca11_ab1e));
    divergent = broadcast(1);
    divergent[31] = 32'd2;
    issue(ST16, divergent, '0);
    receive('1);
    issue(ST16, broadcast(497), '0);
    receive('1);
    if (busy || window_requests != requests_before) $fatal(1, "rejected window store reserved TMEM");
    cta_clear = 1'b1;
    @(negedge clk);
    cta_clear = 1'b0;
    if (fregs[req_wid][3] !== broadcast(32'hca11_ab1e))
      $fatal(1, "cta_clear altered external fregs");
    issue(READ_OP, broadcast(3), '0);
    receive('1);
    for (int slot = 0; slot < 16; slot++) begin
      for (int lane = 0; lane < 32; lane++) data[lane] = slot_word(lane, slot);
      write_freg(req_wid, 4'(slot), data);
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
    // A rejected transfer must preserve memory. Replace fregs[0] before reloading.
    write_freg(req_wid, 4'd0, '0);
    issue(ST16, broadcast(1), '0, 32'hffff_fffe);
    receive('1);
    issue(LD16, broadcast(1), '0);
    receive('0, 3);
    for (int slot = 0; slot < 16; slot++) begin
      for (int lane = 0; lane < 32; lane++) begin
        if (fregs[req_wid][slot][lane] !== slot_word(lane, slot))
          $fatal(1, "LD16(1) mismatch slot %0d lane %0d: exp %h got %h",
                 slot, lane, slot_word(lane, slot), fregs[req_wid][slot][lane]);
      end
    end

    // The adjacent unwritten cell is masked, while all initialized cells survive.
    issue(LD16, '0, '0);
    receive('0);
    if (fregs[req_wid][0] !== '1) $fatal(1, "unwritten column 0 not masked to '1");
    for (int slot = 1; slot < 16; slot++) begin
      for (int lane = 0; lane < 32; lane++) expected[lane] = slot_word(lane, slot - 1);
      if (fregs[req_wid][slot] !== expected)
        $fatal(1, "LD16(0) preserved column mismatch at slot %0d", slot);
    end
    issue(READ_OP, broadcast(17), '0);
    receive('1);

    // Rejected LD16 writes 32'hffff_ffff across err_mask only, leaving inactive lanes intact.
    issue(LD16, broadcast(1), '0, 32'd0);
    receive('1);
    if (fregs[req_wid][0] !== '1) $fatal(1, "zero-mask rejected LD16 corrupted slot 0");
    for (int slot = 1; slot < 16; slot++) begin
      for (int lane = 0; lane < 32; lane++) expected[lane] = slot_word(lane, slot - 1);
      if (fregs[req_wid][slot] !== expected)
        $fatal(1, "zero-mask rejected LD16 corrupted slot %0d", slot);
    end

    issue(LD16, broadcast(1), '0, 32'haaaa_5555);
    receive('1);
    for (int slot = 0; slot < 16; slot++) begin
      for (int lane = 0; lane < 32; lane++) begin
        logic [31:0] prev_val;
        prev_val = (slot == 0) ? 32'hffff_ffff : slot_word(lane, slot - 1);
        if (32'((32'haaaa_5555 >> lane) & 32'd1) != 32'd0) begin
          if (fregs[req_wid][slot][lane] !== 32'hffff_ffff)
            $fatal(1, "rejected LD16 did not write '1 on active lane %0d slot %0d", lane, slot);
        end else begin
          if (fregs[req_wid][slot][lane] !== prev_val)
            $fatal(1, "rejected LD16 overwrote inactive lane %0d slot %0d", lane, slot);
        end
      end
    end

    issue(LD16, broadcast(497), '0);
    receive('1);
    for (int slot = 0; slot < 16; slot++) begin
      if (fregs[req_wid][slot] !== '1)
        $fatal(1, "out-of-range LD16(497) failed to fill '1 in slot %0d", slot);
    end
    issue(LD16, divergent, '0);
    receive('1);
    issue(ST16, broadcast(32'h0001_0001), '0);
    receive('1);
    if (window_requests != requests_before + 3 || window_beats != reads_before + 32 ||
        store_beats != 16 || store_completions != 1)
      $fatal(1, "unexpected backend transactions for register window");

    // A window store can supply old C. A single missing column blocks accumulation.
    for (int lane = 0; lane < 32; lane++) data[lane] = signed_cell(lane, 2);
    for (int slot = 0; slot < 16; slot++) write_freg(req_wid, 4'(slot), data);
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

  function automatic logic [31:0] mx_a(input int dest, scale_a);
    return A_SECOND | (dest << 16) | ((scale_a & 127) << 25);
  endfunction

  function automatic logic [31:0] mx_b(input int scale_a, scale_b);
    return B_SECOND | (scale_b << 16) | ((scale_a >> 7) << 25) | 32'h4000_0000;
  endfunction

  task automatic fill_mx_panel(input bit is_b);
    warp_t data;
    int index;
    logic [3:0] nibble;
    for (int line = 0; line < (is_b ? 16 : 8); line++) begin
      for (int lane = 0; lane < 32; lane++) begin
        index = 4 * line + lane / 8;
        if (is_b)
          nibble = ((lane % 8 < 4) && index[0]) ? 4'h4 : 4'h2;
        else
          nibble = ((lane % 8 < 4) ? 4'h2 : 4'h4) | ((index >= 16) ? 4'h8 : 4'h0);
        data[lane] = {8{nibble}};
      end
      issue(STORE, broadcast((is_b ? B_SECOND : A_SECOND) + 128 * line), data);
      receive('0);
    end
  endtask

  task automatic check_mxfp4();
    warp_t data;
    logic older_record;
    int older_acks, scale_grants, sa0, sa1, sb0, sb1;
    fill_mx_panel(1'b0);
    fill_mx_panel(1'b1);
    issue(MMA, broadcast(mx_a(64, 511)), broadcast(mx_b(511, 509)));
    receive('1); // All three scale columns still lack a writer.
    for (int slot = 0; slot < 16; slot++) begin
      for (int lane = 0; lane < 32; lane++) begin
        case (slot)
          13: data[lane] = (128 << 8) | (127 + lane % 2); // B columns 0..31
          14: data[lane] = (127 << 8) | (128 + lane % 2); // B columns 32..63
          15: data[lane] = ((128 - lane % 2) << 8) | (127 + lane % 2); // A rows
          default: data[lane] = '0;
        endcase
      end
      write_freg(req_wid, 4'(slot), data);
    end
    issue(ST16, broadcast(496), '0);
    receive('0);
    issue(MMA, broadcast(mx_a(64, 495)), broadcast(mx_b(495, 509)));
    receive('1);
    issue(MMA, broadcast(mx_a(64, 511)), broadcast(mx_b(511, 495)));
    receive('1);
    issue(MMA, broadcast(mx_a(64, 511)), broadcast(mx_b(511, 511)));
    receive('1);
    issue(MMA, broadcast(mx_a(448, 511)), broadcast(mx_b(511, 509)));
    receive('1);
    issue(MMA, broadcast(mx_a(64, 511)), broadcast(mx_b(511, 509) | 32'h0800_0000));
    receive('1);
    issue(MMA, broadcast(mx_a(64, 511)), broadcast(mx_b(511, 509) & 32'hbfff_ffff));
    receive('1);
    if (launches != 9) $fatal(1, "malformed MX descriptors reached backend");

    issue(MMA, broadcast(mx_a(64, 511)), broadcast(mx_b(511, 509)));
    receive('0);
    issue(MMA, broadcast(mx_a(64, 511)), broadcast(mx_b(511, 509) | ACCUMULATE));
    receive('0);
    for (int col = 0; col < 64; col++) begin
      for (int row = 0; row < 32; row++) begin
        sa0 = 1 + row % 2;
        sa1 = 2 - row % 2;
        sb0 = (1 + col % 2) * ((col < 32) ? 1 : 2);
        sb1 = (col < 32) ? 2 : 1;
        // Each command contributes two 32-term sums. The second adds old D.
        data[row] = signed_cell(row, 64 * (sa0 * (1 + col % 2) * sb0 + 2 * sa1 * sb1));
      end
      issue(READ_OP, broadcast(64 + col), '0);
      receive(data);
    end

    // The preceding BF16 writer produces the younger MX A-scale column.
    test_barrier_stall = 1'b1;
    older_record = dut.u_backend.rec_accept_id;
    older_acks = 0;
    scale_grants = 0;
    fork
      begin
        issue(MMA, broadcast(A_BASE | (128 << 16)), broadcast(B_BASE));
        receive('0);
        issue(MMA, broadcast(mx_a(256, 129)), broadcast(mx_b(129, 509)));
        receive('0);
      end
      begin
        while (scale_grants == 0) begin
          @(posedge clk);
          for (int bank = 0; bank < vbw_pkg::TMEM_BANKS; bank++) begin
            if (dut.u_backend.tc_rd_req_valid[bank] && dut.u_backend.tc_rd_req_ready[bank] &&
                read_tags[bank].kind == vbw_pkg::TC_RD_SA) begin
              if (older_acks != 512) $fatal(1, "overlapping scale read saw only %0d ACKs", older_acks);
              scale_grants++;
            end
          end
          for (int bank = 0; bank < vbw_pkg::TMEM_BANKS; bank++) begin
            if (dut.u_backend.tc_wr_ack_valid[bank] &&
                ack_tags[bank].rec_id == older_record) older_acks++;
          end
        end
        @(negedge clk);
      end
    join
    if (completions != 11 || launches != 13) $fatal(1, "scale handoff waited for the barrier");
    test_barrier_stall = 1'b0;
    issue(WAIT_OP, '0, '0);
    receive('0);
    if (completions != 13 || busy) $fatal(1, "dependent scale commands failed to drain");
  endtask

  function automatic warp_t panel_line(input int line, input bit second);
    warp_t data;
    int index, k;
    bit is_b;
    is_b = line >= 8;
    for (int lane = 0; lane < 32; lane++) begin
      index = 4 * (is_b ? line - 8 : line) + lane / 8;
      k = 2 * (lane % 8);
      data[lane] = {operand(is_b, index, k + 1, second), operand(is_b, index, k, second)};
    end
    return data;
  endfunction

  // Supply 8 little-endian words per accepted read, with independent gaps
  // in request readiness and response validity. Check every SRAM write.
  task automatic serve_panel(input logic [31:0] global_base, input int local_base, input bit second,
                             input bit release_mma_with_final_write = 1'b0);
    logic [1023:0] expected;
    int word_index;
    for (int burst = 0; burst < 48; burst++) begin
      while (!dma_req_valid) @(negedge clk);
      repeat (1 + burst % 3) begin
        @(negedge clk);
        if (!dma_req_valid || dma_req_addr != global_base + 64 * burst || !busy)
          $fatal(1, "unstable or incorrect DMA read %0d", burst);
      end
      dma_req_ready = 1'b1;
      @(negedge clk);
      dma_req_ready = 1'b0;
      expected = panel_line(burst / 2, second);
      for (int beat = 0; beat < 8; beat++) begin
        if (beat == 3) repeat (2) @(negedge clk);
        word_index = (burst % 2) * 8 + beat;
        dma_rsp_valid = 1'b1;
        dma_rsp_last = beat == 7;
        dma_rsp_data = expected[64 * word_index +: 64];
        if (release_mma_with_final_write && burst == 47 && beat == 7) begin
          if (!dut.barrier_valid) $fatal(1, "expected a held MMA event on final COPY beat");
          test_barrier_stall = 1'b0;
        end
        do @(posedge clk); while (!dma_rsp_ready);
        if (dut.copy_write != (word_index == 15))
          $fatal(1, "DMA line wrote on the wrong beat");
        if (dut.copy_write && ((dut.copy_write_line != 9'(local_base / 128 + burst / 2))
                              || (dut.copy_write_data !== expected)))
          $fatal(1, "incorrect DMA line %0d", burst / 2);
        @(negedge clk);
        dma_rsp_valid = 1'b0;
        dma_rsp_last = 1'b0;
      end
    end
  endtask

  task automatic check_copy();
    warp_t divergent;
    issue(COPY, broadcast(32'hffff_f440), '0);
    receive('1);
    issue(COPY, broadcast(32'h1000_0020), '0);
    receive('1);
    issue(COPY, '0, broadcast(65536 - 3072 + 128));
    receive('1);
    issue(COPY, '0, broadcast(64));
    receive('1);
    divergent = '0;
    divergent[31] = 32'd64;
    issue(COPY, divergent, '0);
    receive('1);
    issue(COPY, '0, '0, 32'hffff_fffe);
    receive('1);
    if (copy_launches != 0 || dma_req_valid) $fatal(1, "invalid COPY reached global bus");

    // The last legal source and destination panels end at their address-space boundaries.
    issue(COPY, broadcast(32'hffff_f400), broadcast(A_BASE));
    receive('0, 4);
    issue(WAIT_OP, '0, '0);
    receive('0);
    if (!dut.copy_busy) $fatal(1, "WAIT_MMA stalled on an unrelated copy");
    fork
      begin
        issue(WAIT_COPY, '0, '0);
      end
      begin
        expect_stall(WAIT_COPY, 5);
        serve_panel(32'hffff_f400, A_BASE, 1'b0);
      end
    join
    receive('0);

    test_barrier_stall = 1'b1;
    issue(COPY, broadcast(32'h1000_0040), '0);
    receive('0);
    issue(MMA, broadcast(A_BASE), broadcast(B_BASE));
    receive('0);
    serve_panel(32'h1000_0040, 0, 1'b1);
    issue(WAIT_COPY, '0, '0);
    receive('0);
    if (!dut.barrier_valid || completions != 13) $fatal(1, "WAIT_COPY stalled on an unrelated MMA");
    test_barrier_stall = 1'b0;
    read_tile(1, 1'b0);

    // B ends exactly where COPY starts; the following MMA overlaps only B.
    issue(COPY, broadcast(32'h2000_0000), broadcast(3072));
    receive('0);
    issue(MMA, broadcast(0), broadcast(1024 | ACCUMULATE));
    receive('0);
    fork
      begin
        issue(MMA, broadcast(A_BASE), broadcast(4096 | ACCUMULATE));
        if (copy_finishes != 3) $fatal(1, "overlapping B admitted before final copy write");
      end
      begin
        expect_stall(MMA, 5);
        serve_panel(32'h2000_0000, 3072, 1'b0);
      end
    join
    receive('0);
    read_tile(2, 1'b1);

    issue(COPY, broadcast(32'h3000_0000), '0);
    receive('0);
    fork
      begin
        issue(COPY, broadcast(32'h4000_0000), broadcast(3072));
        if (copy_finishes != 4) $fatal(1, "second COPY reused a busy slot");
      end
      begin
        expect_stall(COPY, 4);
        serve_panel(32'h3000_0000, 0, 1'b1);
      end
    join
    receive('0);
    fork
      begin
        issue(MMA, broadcast(3072), broadcast(B_BASE));
        if (copy_finishes != 5) $fatal(1, "overlapping A admitted before final copy write");
      end
      begin
        expect_stall(MMA, 4);
        serve_panel(32'h4000_0000, 3072, 1'b0);
      end
    join
    receive('0);
    issue(WAIT_OP, '0, '0);
    receive('0);
    issue(COPY, broadcast(32'h5000_0000), '0);
    receive('0);
    fork
      begin
        issue(STORE, broadcast(23 * 128), '1);
        if (copy_finishes != 6) $fatal(1, "scratchpad STORE bypassed final copy write");
      end
      begin
        expect_stall(STORE, 4);
        serve_panel(32'h5000_0000, 0, 1'b0);
      end
    join
    receive('0);
    if (copy_launches != 6 || copy_lines != 144 || launches != 17 ||
        completions != 17 || accepts != replies || busy) $fatal(1, "DMA drain mismatch");
  endtask

  task automatic phase_request(input logic [1:0] wid, input logic [3:0] op,
                               input int slot, argument, expected);
    req_wid = wid;
    issue(op, broadcast(slot), broadcast(argument));
    receive(broadcast(expected));
  endtask

  task automatic check_phases();
    int starting_reads, starting_retirements;
    cta_clear = 1'b1;
    @(negedge clk);
    cta_clear = 1'b0;
    fill_operand(1'b0, A_BASE, 8);
    fill_operand(1'b1, B_BASE, 16);

    // Private fregs survive other warps' writes and full window transfers.
    for (int warp = 0; warp < 4; warp++) begin
      write_freg(2'(warp), 4'd0, broadcast(32'hcc00_0000 + warp));
    end
    for (int slot = 1; slot < 16; slot++) begin
      write_freg(2'd1, 4'(slot), broadcast(slot));
    end
    req_wid = 2'd1;
    issue(ST16, broadcast(256), '0);
    req_wid = 2'd3; // Poison the live owner as soon as the transfer starts.
    receive('0);
    req_wid = 2'd2;
    issue(LD16, broadcast(256), '0);
    req_wid = 2'd0;
    receive('0);
    for (int warp = 0; warp < 4; warp++) begin
      if (fregs[warp][0] !== broadcast(32'hcc00_0000 + ((warp == 2) ? 1 : warp)))
        $fatal(1, "4-warp private window mismatch on warp %0d slot 0", warp);
    end
    for (int slot = 1; slot < 16; slot++) begin
      if (fregs[2][slot] !== broadcast(slot))
        $fatal(1, "4-warp private window mismatch on warp 2 slot %0d", slot);
    end

    phase_request(0, EXPECT_OP, 8, 1, -1);
    phase_request(0, EXPECT_OP, 7, 33, -1);
    phase_request(0, BIND, 7, 0, -1);
    phase_request(3, ARRIVE, 7, 0, -1);
    phase_request(3, ARRIVE, 7, 5, -1);
    phase_request(3, ARRIVE, 7, 4, 0);
    phase_request(3, ARRIVE, 7, 4, -1);
    phase_request(1, ARRIVE, 7, 2, -1);
    phase_request(0, EXPECT_OP, 7, 2, 0);
    phase_request(0, ARRIVE, 7, 4, 0);
    phase_request(1, ARRIVE, 7, 4, 0);
    phase_request(2, ARRIVE, 7, 4, 0);
    phase_request(0, BIND, 7, 0, 0);
    phase_request(0, BIND, 7, 0, -1);
    phase_request(1, BIND, 7, 0, 0);
    phase_request(2, BIND, 7, 0, -1);
    phase_request(1, TEST_OP, 7, 2, -1);
    req_wid = 0;
    issue(COPY, broadcast(32'h6000_0000), '0);
    receive('0);
    test_barrier_stall = 1'b1;
    req_wid = 1;
    issue(MMA, broadcast(A_BASE), broadcast(B_BASE));
    receive('0);
    phase_request(3, TEST_OP, 7, 0, 0);
    serve_panel(32'h6000_0000, 0, 1'b0, 1'b1);
    if (simultaneous_credits != 1) $fatal(1, "COPY and MMA failed to settle together");
    phase_request(3, TEST_OP, 7, 0, 1);
    phase_request(3, ARRIVE, 7, 1, 1); // Last arrival returns the old phase.
    phase_request(3, TEST_OP, 7, 1, 1);

    // A tagged rejection uses the third queue slot in submission order.
    phase_request(0, EXPECT_OP, 4, 3, 0);
    phase_request(0, ARRIVE, 4, 1, 0);
    starting_reads = smem_reads;
    starting_retirements = completions;
    test_barrier_stall = 1'b1;
    for (int i = 0; i < 2; i++) begin
      phase_request(0, BIND, 4, 0, 0);
      issue(MMA, broadcast(A_BASE), broadcast(B_BASE));
      receive('0);
    end
    phase_request(0, BIND, 4, 0, 0);
    fork
      begin
        issue(MMA, broadcast(A_BASE), broadcast(B_BASE), 32'hffff_fffe);
      end
      begin
        while (!dut.barrier_valid) @(negedge clk);
        expect_stall(MMA, 4);
        test_barrier_stall = 1'b0;
        @(negedge clk);
        test_barrier_stall = 1'b1;
      end
    join
    receive('1, 3);
    phase_request(2, TEST_OP, 4, 0, 0);
    if (completions != starting_retirements + 1) $fatal(1, "malformed MMA overtook its predecessor");
    test_barrier_stall = 1'b0;
    issue(WAIT_OP, '0, '0);
    receive('0);
    if (completions != starting_retirements + 3 || smem_reads != starting_reads + 48)
      $fatal(1, "tagged malformed MMA touched operands or lost its event");
    phase_request(2, TEST_OP, 4, 0, 1);

    phase_request(3, EXPECT_OP, 2, 1, 0);
    phase_request(3, ARRIVE, 2, 1, 0);
    phase_request(3, BIND, 2, 0, 0);
    issue(COPY, broadcast(1), '0);
    receive('1, 4);
    phase_request(2, TEST_OP, 2, 0, 1);
    if (copy_launches != 7 || copy_finishes != 7) $fatal(1, "malformed bound COPY touched memory");
    phase_request(0, EXPECT_OP, 6, 32, 0);
    phase_request(0, EXPECT_OP, 6, 1, -1);
    phase_request(1, BIND, 6, 0, 0);
    if (busy) $fatal(1, "unused phase registration prevented CTA retirement");
    cta_clear = 1'b1;
    @(negedge clk);
    cta_clear = 1'b0;
    phase_request(1, BIND, 6, 0, -1);
    phase_request(2, TEST_OP, 4, 0, 0);
    for (int warp = 0; warp < 4; warp++) begin
      req_wid = 2'(warp);
      issue(LD16, '0, '0);
      receive('0);
      for (int slot = 0; slot < 16; slot++) begin
        if (fregs[warp][slot] !== '1)
          $fatal(1, "post-cta_clear LD16 did not mask unwritten TMEM on warp %0d slot %0d", warp, slot);
      end
    end
    req_wid = 2'd0;
  endtask

  function automatic logic [31:0] tma_desc_cfg(input int slot, elem_log2, tile_lines, total_bursts);
    return (32'(slot) & 32'd7) | ((32'(elem_log2) & 32'd3) << 3)
         | ((32'(tile_lines) & 32'h3ff) << 5) | ((32'(total_bursts) & 32'h1ffff) << 15);
  endfunction

  function automatic logic [31:0] tma_issue_cfg(input int local_dst_bytes, desc_slot,
                                                input bit has_bar = 1'b0, input int bar_slot = 0);
    return (32'(local_dst_bytes) & 32'hffff) | ((32'(desc_slot) & 32'd7) << 16)
         | ((32'(bar_slot) & 32'd7) << 19) | (has_bar ? 32'h0040_0000 : 32'd0);
  endfunction

  task automatic serve_tma(input logic [31:0] global_base, input int local_base,
                           input int num_lines, input int line_offset, input bit second);
    logic [1023:0] expected;
    int word_index, total_bursts;
    total_bursts = 2 * num_lines;
    for (int burst = 0; burst < total_bursts; burst++) begin
      while (!dma_req_valid) @(negedge clk);
      repeat (1 + burst % 3) begin
        @(negedge clk);
        if (!dma_req_valid || dma_req_addr != global_base + 32'(64 * burst) || !busy)
          $fatal(1, "unstable or incorrect TMA DMA read burst %0d", burst);
      end
      dma_req_ready = 1'b1;
      @(negedge clk);
      dma_req_ready = 1'b0;
      expected = panel_line(line_offset + burst / 2, second);
      for (int beat = 0; beat < 8; beat++) begin
        if (beat == 3) repeat (2) @(negedge clk);
        word_index = (burst % 2) * 8 + beat;
        dma_rsp_valid = 1'b1;
        dma_rsp_last = beat == 7;
        dma_rsp_data = expected[64 * word_index +: 64];
        do @(posedge clk); while (!dma_rsp_ready);
        if (dut.copy_write != (word_index == 15))
          $fatal(1, "TMA line wrote on the wrong beat");
        if (dut.copy_write && ((dut.copy_write_line != 9'(local_base / 128 + burst / 2))
                              || (dut.copy_write_data !== expected)))
          $fatal(1, "incorrect TMA line %0d", burst / 2);
        if (dut.copy_done != ((burst == total_bursts - 1) && (beat == 7)))
          $fatal(1, "incorrect TMA copy_done timing on burst %0d beat %0d", burst, beat);
        @(negedge clk);
        dma_rsp_valid = 1'b0;
        dma_rsp_last = 1'b0;
      end
    end
  endtask

  task automatic check_tmem_a();
    warp_t data, expected;
    int smem_reads_before, launches_before, completions_before;
    int smem_a_before, tmem_a_before;
    int sa0, sa1, sb0, sb1;
    logic older_rec, younger_rec;
    int x_slice_acks[64];
    int y_tma_grants, y_rg3_grants, ack_stall_rem;
    bit ack_stall_done;

    cta_clear = 1'b1;
    @(negedge clk);
    cta_clear = 1'b0;
    req_wid = 2'd0;

    // Stage BF16 A into TMEM columns 504..511 via ST16(496) while SMEM line 3 holds distinct data.
    for (int w = 0; w < 8; w++) begin
      write_freg(2'd0, 4'(w), broadcast(32'hdead_beef));
      for (int lane = 0; lane < 32; lane++) begin
        data[lane] = {operand(1'b0, lane, 2 * w + 1, 1'b0), operand(1'b0, lane, 2 * w, 1'b0)};
      end
      write_freg(2'd0, 4'(8 + w), data);
    end
    issue(ST16, broadcast(496), '0);
    receive('0);
    fill_operand(1'b0, A_SECOND, 8, 1'b1);
    fill_operand(1'b1, B_BASE, 16, 1'b0);
    fill_operand(1'b1, B_SECOND, 16, 1'b1);

    smem_reads_before = smem_reads;
    launches_before = launches;
    completions_before = completions;
    smem_a_before = int'(dut.u_backend.perf_o.smem_rd_grants_a);
    tmem_a_before = int'(dut.u_backend.perf_o.tmem_rd_grants_a);
    issue(MMA, broadcast(504), broadcast(B_BASE | A_TMEM));
    receive('0);
    issue(WAIT_OP, '0, '0);
    receive('0);
    if (launches != launches_before + 1 || completions != completions_before + 1)
      $fatal(1, "BF16 A_TMEM MMA launch/completion mismatch");
    if (smem_reads != smem_reads_before + 16)
      $fatal(1, "BF16 A_TMEM expected 16 SMEM reads (B-only), got %0d", smem_reads - smem_reads_before);
    if (int'(dut.u_backend.perf_o.smem_rd_grants_a) != smem_a_before ||
        int'(dut.u_backend.perf_o.tmem_rd_grants_a) != tmem_a_before + 64)
      $fatal(1, "BF16 A_TMEM perf counter mismatch");
    read_tile(1, 1'b0);

    smem_reads_before = smem_reads;
    issue(MMA, broadcast(504), broadcast(B_SECOND | A_TMEM | ACCUMULATE));
    receive('0);
    issue(WAIT_OP, '0, '0);
    receive('0);
    if (smem_reads != smem_reads_before + 16)
      $fatal(1, "accumulating BF16 A_TMEM expected 16 SMEM reads, got %0d", smem_reads - smem_reads_before);
    for (int col = 0; col < 64; col++) begin
      for (int lane = 0; lane < 32; lane++)
        expected[lane] = signed_cell(lane, product(lane, col, 1'b0)
                                          + (9 + col + 3 * (lane % 16)));
      issue(READ_OP, broadcast(col), '0);
      receive(expected);
    end

    // Rejections for A_TMEM: misaligned a_col, > 504, unwritten, D overlap, BF16 rs1[31:25] != 0.
    launches_before = launches;
    smem_reads_before = smem_reads;
    issue(MMA, broadcast(506 | (64 << 16)), broadcast(B_BASE | A_TMEM));
    receive('1);
    issue(MMA, broadcast(1 | (64 << 16)), broadcast(B_BASE | A_TMEM));
    receive('1);
    issue(MMA, broadcast(508 | (64 << 16)), broadcast(B_BASE | A_TMEM));
    receive('1);
    issue(MMA, broadcast(128 | (64 << 16)), broadcast(B_BASE | A_TMEM));
    receive('1);
    issue(MMA, broadcast(60 | (128 << 16)), broadcast(B_BASE | A_TMEM));
    receive('1);
    issue(MMA, broadcast(504 | (448 << 16)), broadcast(B_BASE | A_TMEM));
    receive('1);
    issue(MMA, broadcast(4 | (0 << 16)), broadcast(B_BASE | A_TMEM));
    receive('1);
    issue(MMA, broadcast(4 | (8 << 16)), broadcast(B_BASE | A_TMEM));
    receive('1);
    issue(MMA, broadcast(504 | (64 << 16) | (1 << 25)), broadcast(B_BASE | A_TMEM));
    receive('1);
    if (launches != launches_before || smem_reads != smem_reads_before)
      $fatal(1, "rejected A_TMEM reached backend or SMEM");

    // MXFP4 A_TMEM MMA staged via ST16(128), scales at 509..511, B at B_SECOND.
    for (int w = 0; w < 8; w++) begin
      for (int lane = 0; lane < 32; lane++) begin
        logic [3:0] nibble;
        nibble = ((w < 4) ? 4'h2 : 4'h4) | ((lane >= 16) ? 4'h8 : 4'h0);
        data[lane] = {8{nibble}};
      end
      write_freg(2'd0, 4'(w), data);
    end
    issue(ST16, broadcast(128), '0);
    receive('0);
    for (int slot = 0; slot < 16; slot++) begin
      for (int lane = 0; lane < 32; lane++) begin
        case (slot)
          13: data[lane] = (128 << 8) | (127 + lane % 2);
          14: data[lane] = (127 << 8) | (128 + lane % 2);
          15: data[lane] = ((128 - lane % 2) << 8) | (127 + lane % 2);
          default: data[lane] = '0;
        endcase
      end
      write_freg(2'd0, 4'(slot), data);
    end
    issue(ST16, broadcast(496), '0);
    receive('0);
    fill_mx_panel(1'b1);

    smem_reads_before = smem_reads;
    smem_a_before = int'(dut.u_backend.perf_o.smem_rd_grants_a);
    issue(MMA, broadcast(128 | (192 << 16) | ((511 & 127) << 25)),
          broadcast(B_SECOND | (509 << 16) | ((511 >> 7) << 25) | 32'h6000_0000));
    receive('0);
    issue(WAIT_OP, '0, '0);
    receive('0);
    if (smem_reads != smem_reads_before + 16 ||
        int'(dut.u_backend.perf_o.smem_rd_grants_a) != smem_a_before)
      $fatal(1, "MXFP4 A_TMEM issued unexpected SMEM reads (%0d)", smem_reads - smem_reads_before);
    for (int col = 0; col < 64; col++) begin
      for (int row = 0; row < 32; row++) begin
        sa0 = 1 + row % 2;
        sa1 = 2 - row % 2;
        sb0 = (1 + col % 2) * ((col < 32) ? 1 : 2);
        sb1 = (col < 32) ? 2 : 1;
        expected[row] = signed_cell(row, 32 * (sa0 * (1 + col % 2) * sb0 + 2 * sa1 * sb1));
      end
      issue(READ_OP, broadcast(192 + col), '0);
      receive(expected);
    end

    // Queued D -> TMEM-A dependency handoff under test_barrier_stall = 1.
    // X writes D[r,c] = (1 + r/128) + (127 + c%4) * 2^-16 = {bf16(1 + r/128), bf16(2^(c%4))}.
    // Y reads TMEM-A from a_col = 64 + 56 = 120 (slices 16*rg + 14 and 16*rg + 15).
    cta_clear = 1'b1;
    @(negedge clk);
    cta_clear = 1'b0;
    for (int line = 0; line < 8; line++) begin
      warp_t words;
      for (int lane = 0; lane < 32; lane++) begin
        int r, k;
        r = 4 * line + lane / 8;
        k = 2 * (lane % 8);
        if (k == 0) words[lane] = {16'h3780, 16'(16'h3f80 + 16'(r))};
        else words[lane] = 32'd0;
      end
      issue(STORE, broadcast(A_BASE + 128 * line), words);
      receive('0);
    end
    for (int line = 0; line < 16; line++) begin
      warp_t words;
      for (int lane = 0; lane < 32; lane++) begin
        int c, k;
        logic [31:0] b1;
        c = 4 * line + lane / 8;
        k = 2 * (lane % 8);
        b1 = float_bits(127 + (c % 4));
        if (k == 0) words[lane] = {b1[31:16], 16'h3f80};
        else words[lane] = 32'd0;
      end
      issue(STORE, broadcast(B_BASE + 128 * line), words);
      receive('0);
    end
    for (int line = 0; line < 16; line++) begin
      warp_t words;
      for (int lane = 0; lane < 32; lane++) begin
        int c, k;
        logic [31:0] b0, b1;
        c = 4 * line + lane / 8;
        k = 2 * (lane % 8);
        b0 = (k == 0) ? float_bits(1 + c) : float_bits(1 + ((c + k) % 4));
        b1 = float_bits(1 + ((c + k + 1) % 4));
        words[lane] = {b1[31:16], b0[31:16]};
      end
      issue(STORE, broadcast(B_SECOND + 128 * line), words);
      receive('0);
    end

    test_barrier_stall = 1'b1;
    older_rec = dut.u_backend.rec_accept_id;
    younger_rec = ~older_rec;
    for (int s = 0; s < 64; s++) x_slice_acks[s] = 0;
    y_tma_grants = 0;
    y_rg3_grants = 0;
    ack_stall_rem = 0;
    ack_stall_done = 1'b0;
    launches_before = launches;
    completions_before = completions;
    smem_reads_before = smem_reads;

    fork
      begin
        issue(MMA, broadcast(A_BASE | (64 << 16)), broadcast(B_BASE));
        receive('0);
        issue(MMA, broadcast(120 | (128 << 16)), broadcast(B_SECOND | A_TMEM));
        receive('0);
      end
      begin
        while (y_tma_grants < 64) begin
          @(posedge clk);
          for (int bank = 0; bank < vbw_pkg::TMEM_BANKS; bank++) begin
            if (dut.u_backend.tc_rd_req_valid[bank] && dut.u_backend.tc_rd_req_ready[bank] &&
                read_tags[bank].kind == vbw_pkg::TC_RD_A &&
                read_tags[bank].rec_id == younger_rec) begin
              logic [1:0] rg;
              int exp_slice;
              rg = dut.u_backend.tc_rd_req_addr[bank][7:6];
              exp_slice = 16 * int'(rg) + 14 + int'(read_tags[bank].half_idx);
              if (x_slice_acks[exp_slice] != 8)
                $fatal(1, "TMEM-A read rg=%0d h=%0d granted with only %0d/8 ACKs on slice %0d",
                       rg, read_tags[bank].half_idx, x_slice_acks[exp_slice], exp_slice);
              y_tma_grants++;
              if (rg == 2'd3) y_rg3_grants++;
            end
          end
          for (int bank = 0; bank < vbw_pkg::TMEM_BANKS; bank++) begin
            if (dut.u_backend.tc_wr_ack_valid[bank] && ack_tags[bank].rec_id == older_rec)
              x_slice_acks[ack_tags[bank].slice_idx]++;
          end
          @(negedge clk);
          if (!ack_stall_done && x_slice_acks[60] == 8) begin
            ack_stall_done = 1'b1;
            ack_stall_rem = 6;
            test_window_ack_stall = 1'b1;
          end else if (ack_stall_rem > 0) begin
            if (y_rg3_grants != 0 && (x_slice_acks[62] < 8 || x_slice_acks[63] < 8))
              $fatal(1, "TMEM-A rg=3 granted during stalled slice 62/63 ACKs");
            ack_stall_rem--;
            if (ack_stall_rem == 0) test_window_ack_stall = 1'b0;
          end
        end
      end
    join

    test_window_ack_stall = 1'b0;
    if (launches != launches_before + 2 || completions != completions_before)
      $fatal(1, "queued D -> TMEM-A handoff failed under barrier stall");
    test_barrier_stall = 1'b0;
    issue(WAIT_OP, '0, '0);
    receive('0);
    if (completions != completions_before + 2 || smem_reads != smem_reads_before + 40)
      $fatal(1, "queued D -> TMEM-A drain/SMEM count mismatch (%0d)", smem_reads - smem_reads_before);

    for (int col = 0; col < 64; col++) begin
      int sum_even, sum_odd_b, total_num;
      sum_even = 1 + col;
      for (int w = 1; w < 8; w++) sum_even += (1 << (w % 4)) * (1 + ((col + 2 * w) % 4));
      sum_odd_b = 0;
      for (int w = 0; w < 8; w++) sum_odd_b += (1 + ((col + 2 * w + 1) % 4));
      for (int row = 0; row < 32; row++) begin
        total_num = 128 * sum_even + (128 + row) * sum_odd_b;
        expected[row] = float_bits(total_num) - (32'd7 << 23);
      end
      issue(READ_OP, broadcast(128 + col), '0);
      receive(expected);
    end
  endtask

  task automatic check_tma_1d();
    warp_t expected;
    int copy_launches_before, copy_finishes_before, copy_lines_before;
    int store_stall_cycles;

    cta_clear = 1'b1;
    @(negedge clk);
    cta_clear = 1'b0;
    req_wid = 2'd0;

    copy_launches_before = copy_launches;
    copy_finishes_before = copy_finishes;
    copy_lines_before = copy_lines;

    // TMA rejections: unprogrammed slot, malformed TMA_DESC, bad coordinates/sizes, illegal inline bind.
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 7)), '0);
    receive('1);
    issue(TMA_DESC, broadcast(32'h1000_0020), broadcast(tma_desc_cfg(7, 2, 8, 16)));
    receive('1);
    issue(TMA_DESC, broadcast(32'h1000_0000), broadcast(tma_desc_cfg(7, 2, 0, 16)));
    receive('1);
    issue(TMA_DESC, broadcast(32'h1000_0000), broadcast(tma_desc_cfg(7, 2, 513, 1026)));
    receive('1);
    issue(TMA_DESC, broadcast(32'h1000_0000), broadcast(tma_desc_cfg(7, 2, 8, 15)));
    receive('1);
    issue(TMA_DESC, broadcast(32'hffff_fc00), broadcast(tma_desc_cfg(7, 2, 8, 17)));
    receive('1);
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 7)), '0);
    receive('1);

    // Program slot 1: 8-line (1,024 B A-only) window within a 32-burst (2,048 B) 1D buffer.
    issue(TMA_DESC, broadcast(32'h8000_0000), broadcast(tma_desc_cfg(1, 2, 8, 32)));
    receive('0);
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 1)), broadcast(272)); // 17 + 16 = 33 > 32
    receive('1);
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 1)), broadcast(32'h4000_0000)); // 35-bit overflow
    receive('1);
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 1)), broadcast(1)); // unaligned 4 B
    receive('1);
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 1)), broadcast(15)); // unaligned 60 B
    receive('1);
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(65536 - 1024 + 128, 1)), '0); // oversized local_dst
    receive('1);
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(64, 1)), '0); // unaligned local_dst
    receive('1);
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 1) | (1 << 23)), '0); // reserved rs1[31:23]
    receive('1);

    // Illegal inline barrier slot (unbound == 0) must not corrupt unbound_q or existing BIND.
    phase_request(0, EXPECT_OP, 4, 1, 0);
    phase_request(0, ARRIVE, 4, 1, 0);
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 1, 1'b1, 5)), '0); // slot 5 has unbound == 0
    receive('1);
    phase_request(0, BIND, 4, 0, 0);
    phase_request(0, EXPECT_OP, 5, 1, 0);
    phase_request(0, ARRIVE, 5, 1, 0);
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 1, 1'b1, 5)), '0); // warp 0 already holds BIND on slot 4
    receive('1);
    phase_request(1, TEST_OP, 5, 0, 0);
    // Warp 0's BIND on slot 4 remains intact; settle it via rejected unbound COPY.
    req_wid = 2'd0;
    issue(COPY, broadcast(1), '0);
    receive('1);
    phase_request(1, TEST_OP, 4, 0, 1);
    // Slot 5 still has unbound == 1; warp 1 inline-binds slot 5 with bad elem_coord, settling 1 event.
    req_wid = 2'd1;
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 1, 1'b1, 5)), broadcast(1));
    receive('1);
    phase_request(1, TEST_OP, 5, 0, 1);
    // Slot 5's prior failed inline-bind from warp 0 did not underflow unbound_q[5].
    phase_request(0, EXPECT_OP, 6, 1, 0);
    phase_request(0, ARRIVE, 6, 1, 0);
    req_wid = 2'd0;
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 1, 1'b1, 7)), '0); // slot 7 unbound == 0
    receive('1);
    phase_request(0, EXPECT_OP, 7, 1, 0);
    phase_request(0, ARRIVE, 7, 1, 0);
    phase_request(0, TEST_OP, 6, 0, 0);
    phase_request(0, TEST_OP, 7, 0, 0);

    if (copy_launches != copy_launches_before || dma_req_valid)
      $fatal(1, "rejected TMA_ISSUE reached DMA");

    // Settle slot 6 via rejected inline-bound TMA_ISSUE and slot 7 via legal 8-line transfer.
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 1, 1'b1, 6)), broadcast(1));
    receive('1);
    phase_request(0, TEST_OP, 6, 0, 1);

    // 1) 8-line (1,024 B A-only) TMA_ISSUE with inline barrier binding on slot 7.
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(0, 1, 1'b1, 7)), broadcast(256)); // 256 * 4 = 1024
    receive('0);
    serve_tma(32'h8000_0400, 0, 8, 0, 1'b0);
    phase_request(0, TEST_OP, 7, 0, 1);

    // 2) 16-line (2,048 B B-only) TMA_ISSUE to lines 8..23 with disjoint & conflicting OP_STORE overlap.
    issue(TMA_DESC, broadcast(32'h9000_0000), broadcast(tma_desc_cfg(2, 1, 16, 64)));
    receive('0);
    phase_request(0, EXPECT_OP, 2, 1, 0);
    phase_request(0, ARRIVE, 2, 1, 0);
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(1024, 2, 1'b1, 2)), broadcast(1024)); // 1024 * 2 = 2048
    receive('0);
    store_stall_cycles = 0;
    bg_tma_gbase = 32'h9000_0800;
    bg_tma_lbase = 1024;
    bg_tma_lines = 16;
    bg_tma_loff = 8;
    bg_tma_second = 1'b0;
    bg_tma_done = 1'b0;
    bg_tma_req = 1'b1;

    repeat (4) @(negedge clk);
    if (!dut.copy_busy) $fatal(1, "TMA 16-line copy was not active for overlap check");
    issue(STORE, broadcast(7 * 128), panel_line(7, 1'b0));
    receive('0);
    if (!dut.copy_busy || copy_finishes != copy_finishes_before + 1)
      $fatal(1, "disjoint STORE to line 7 waited for copy_done");
    issue(STORE, broadcast(24 * 128), '0);
    receive('0);
    if (!dut.copy_busy || copy_finishes != copy_finishes_before + 1)
      $fatal(1, "disjoint STORE to line 24 waited for copy_done");
    // Conflicting STORE to line 23 (inside lines 8..23) must stall until copy_done.
    req_valid = 1'b1;
    req_op = STORE;
    req_rs1 = broadcast(23 * 128);
    req_rs2 = panel_line(23, 1'b0);
    req_mask = '1;
    do begin
      @(posedge clk);
      if (!req_ready) store_stall_cycles++;
    end while (!req_ready);
    if (copy_finishes != copy_finishes_before + 2)
      $fatal(1, "conflicting STORE to line 23 bypassed active TMA transfer");
    @(negedge clk);
    req_valid = 1'b0;
    req_rs1 = '1;
    req_rs2 = '1;
    req_mask = '0;
    if (store_stall_cycles < 4)
      $fatal(1, "conflicting STORE to line 23 stalled only %0d cycles", store_stall_cycles);
    receive('0);
    while (!bg_tma_done) @(negedge clk);
    bg_tma_req = 1'b0;
    @(negedge clk);
    phase_request(0, TEST_OP, 2, 0, 1);

    issue(MMA, broadcast(0), broadcast(1024));
    receive('0);
    issue(WAIT_OP, '0, '0);
    receive('0);
    read_tile(1, 1'b0);

    // 3) 24-line (3,072 B) TMA_ISSUE to lines 488..511 with inline barrier binding on slot 3.
    issue(TMA_DESC, broadcast(32'ha000_0000), broadcast(tma_desc_cfg(3, 0, 24, 48)));
    receive('0);
    phase_request(0, EXPECT_OP, 3, 1, 0);
    phase_request(0, ARRIVE, 3, 1, 0);
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(65536 - 3072, 3, 1'b1, 3)), '0);
    receive('0);
    serve_tma(32'ha000_0000, 62464, 24, 0, 1'b1);
    phase_request(0, TEST_OP, 3, 0, 1);

    issue(MMA, broadcast(62464 | (64 << 16)), broadcast(63488));
    receive('0);
    issue(WAIT_OP, '0, '0);
    receive('0);
    for (int col = 0; col < 64; col++) begin
      for (int lane = 0; lane < 32; lane++)
        expected[lane] = signed_cell(lane, product(lane, col, 1'b1));
      issue(READ_OP, broadcast(64 + col), '0);
      receive(expected);
    end

    if (copy_launches != copy_launches_before + 3 ||
        copy_finishes != copy_finishes_before + 3 ||
        copy_lines != copy_lines_before + 48 ||
        accepts != replies || busy)
      $fatal(1, "check_tma_1d drain or count mismatch");
  endtask

  task automatic check_phase_wait();
    int waits_observed;
    cta_clear = 1'b1;
    @(negedge clk);
    cta_clear = 1'b0;
    req_wid = 2'd0;

    fill_operand(1'b0, A_BASE, 8);
    fill_operand(1'b1, B_BASE, 16);
    issue(TMA_DESC, broadcast(32'hb000_0000), broadcast(tma_desc_cfg(0, 2, 8, 16)));
    receive('0);

    // 1) PHASE_WAIT parks warp 0 immediately and returns 1 on rsp_valid; other warps run concurrently;
    //    warp_waiting[0] clears on the exact ARRIVE edge that flips the phase.
    phase_request(0, ARRIVE, 0, 2, 0);
    req_wid = 2'd0;
    issue(PHASE_WAIT, broadcast(0), broadcast(0));
    if (!rsp_valid || rsp_data !== broadcast(32'd1) || warp_waiting !== 4'b0001 || !busy)
      $fatal(1, "PHASE_WAIT failed to park warp 0 immediately");
    receive(broadcast(32'd1));
    // Nested PHASE_WAIT on already-parked warp 0 must reject without clearing warp_waiting.
    phase_request(0, PHASE_WAIT, 0, 0, -1);
    if (warp_waiting !== 4'b0001) $fatal(1, "nested PHASE_WAIT altered warp_waiting");

    // Other warps continue issuing ARRIVE, MMA, and TMA_ISSUE without stalling while warp 0 is parked.
    phase_request(1, EXPECT_OP, 1, 1, 0);
    phase_request(1, ARRIVE, 1, 2, 0);
    req_wid = 2'd2;
    issue(MMA, broadcast(A_BASE), broadcast(B_BASE));
    receive('0);
    req_wid = 2'd3;
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(100 * 128, 0, 1'b1, 1)), '0);
    receive('0);
    serve_tma(32'hb000_0000, 100 * 128, 8, 0, 1'b0);
    req_wid = 2'd2;
    issue(WAIT_OP, '0, '0);
    receive('0);
    if (warp_waiting !== 4'b0001) $fatal(1, "unrelated work cleared warp_waiting[0]");

    req_wid = 2'd1;
    issue(ARRIVE, broadcast(0), broadcast(2));
    if (warp_waiting !== 4'b0000)
      $fatal(1, "warp_waiting[0] did not clear on ARRIVE phase-flip edge");
    receive(broadcast(32'd0));
    phase_request(0, TEST_OP, 0, 0, 1);

    // 2) warp_waiting clears on the exact MMA barrier credit edge.
    phase_request(0, EXPECT_OP, 2, 1, 0);
    phase_request(0, ARRIVE, 2, 1, 0);
    phase_request(1, BIND, 2, 0, 0);
    test_barrier_stall = 1'b1;
    req_wid = 2'd1;
    issue(MMA, broadcast(A_BASE | (64 << 16)), broadcast(B_BASE));
    receive('0);
    while (!dut.barrier_valid) @(negedge clk);
    phase_request(0, PHASE_WAIT, 2, 0, 1);
    if (warp_waiting !== 4'b0001) $fatal(1, "warp 0 failed to park before MMA credit");
    test_barrier_stall = 1'b0;
    @(posedge clk);
    if (!dut.barrier_valid || !dut.barrier_ready)
      $fatal(1, "expected MMA barrier handshake on credit edge");
    @(negedge clk);
    if (warp_waiting !== 4'b0000)
      $fatal(1, "warp_waiting[0] did not clear on MMA credit edge");
    phase_request(0, TEST_OP, 2, 0, 1);

    // 3) warp_waiting clears on the exact TMA_ISSUE completion credit edge while another warp issues MMA.
    phase_request(2, EXPECT_OP, 3, 1, 0);
    phase_request(2, ARRIVE, 3, 1, 0);
    req_wid = 2'd1;
    issue(TMA_ISSUE, broadcast(tma_issue_cfg(256 * 128, 0, 1'b1, 3)), '0);
    receive('0);
    phase_request(2, PHASE_WAIT, 3, 0, 1);
    if (warp_waiting !== 4'b0100) $fatal(1, "warp 2 failed to park before TMA credit");
    req_wid = 2'd3;
    issue(MMA, broadcast(A_BASE), broadcast(B_BASE));
    receive('0);
    serve_tma(32'hb000_0000, 256 * 128, 8, 0, 1'b0);
    if (warp_waiting !== 4'b0000)
      $fatal(1, "warp_waiting[2] did not clear on TMA copy_done credit edge");
    phase_request(2, TEST_OP, 3, 0, 1);

    // 4) PHASE_WAIT when phase has already flipped never asserts warp_waiting.
    waits_observed = warp2_wait_cycles;
    req_wid = 2'd2;
    issue(PHASE_WAIT, broadcast(3), broadcast(0));
    receive(broadcast(32'd1));
    if (warp2_wait_cycles != waits_observed || warp_waiting !== 4'b0000)
      $fatal(1, "already-flipped PHASE_WAIT asserted warp_waiting");

    // 5) Two warps parked on one slot both wake on the same ARRIVE edge.
    phase_request(0, ARRIVE, 5, 3, 0);
    phase_request(3, ARRIVE, 5, 3, 0);
    phase_request(0, PHASE_WAIT, 5, 0, 1);
    phase_request(3, PHASE_WAIT, 5, 0, 1);
    if (warp_waiting !== 4'b1001) $fatal(1, "warps 0 and 3 failed to co-park");
    req_wid = 2'd1;
    issue(ARRIVE, broadcast(5), broadcast(3));
    if (warp_waiting !== 4'b0000) $fatal(1, "co-parked warps failed to wake together");
    receive(broadcast(32'd0));

    // 6) PHASE_WAIT rejections: out-of-range slot, invalid phase bit, partial mask, non-uniform args.
    phase_request(0, PHASE_WAIT, 8, 0, -1);
    phase_request(0, PHASE_WAIT, 0, 2, -1);
    issue(PHASE_WAIT, broadcast(0), broadcast(0), 32'hffff_fffe);
    receive('1);
    begin
      warp_t div_arg;
      div_arg = broadcast(0);
      div_arg[0] = 32'd1;
      issue(PHASE_WAIT, div_arg, broadcast(0));
      receive('1);
      issue(PHASE_WAIT, broadcast(0), div_arg);
      receive('1);
    end
    if (warp_waiting !== 4'b0000) $fatal(1, "rejected PHASE_WAIT asserted warp_waiting");

    req_wid = 2'd0;
    issue(WAIT_OP, '0, '0);
    receive('0);
    if (accepts != replies || busy) $fatal(1, "check_phase_wait drain mismatch");
  endtask

  initial begin
    warp_t divergent;
    test_barrier_stall = 1'b0;
    test_smem_rsp_stall = 1'b0;
    rst_n = 1'b0;
    req_wid = 2'd0;
    dma_req_ready = 1'b0;
    dma_rsp_valid = 1'b0;
    dma_rsp_last = 1'b0;
    test_window_ack_stall = 1'b0;
    cta_clear = 1'b0;
    req_valid = 1'b0;
    rsp_ready = 1'b0;
    tb_freg_wr_en = 1'b0;
    tb_freg_wr_wid = '0;
    tb_freg_wr_addr = '0;
    tb_freg_wr_data = '0;
    test_stage = 0;
    bg_tma_req = 1'b0;
    bg_tma_done = 1'b0;
    bg_tma_gbase = '0;
    bg_tma_lbase = 0;
    bg_tma_lines = 0;
    bg_tma_loff = 0;
    bg_tma_second = 1'b0;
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
    check_mxfp4();
    if (accepts != replies) $fatal(1, "MX response count mismatch");
    check_copy();
    check_phases();
    if (accepts != replies || busy) $fatal(1, "phase response or final CTA drain mismatch");
    test_stage = 1;
    while (test_stage != 4) @(negedge clk);
    $display("PASS adapter: %0d requests/replies, %0d MMA completions, 24608 BF16 and 4096 MXFP4 cells, 512 raw window words, %0d copied lines, %0d load beats, %0d store beats, %0d wait stall cycles, %0d full-queue stall cycles",
             replies, completions, copy_lines, window_beats, store_beats, wait_stalls, mma_stalls);
    $finish;
  end

  initial begin
    @(posedge rst_n);
    while (test_stage != 1) @(negedge clk);
    check_tmem_a();
    if (accepts != replies || busy) $fatal(1, "TMEM-A response or CTA drain mismatch");
    test_stage = 2;
  end

  initial begin
    @(posedge rst_n);
    while (test_stage != 2) @(negedge clk);
    check_tma_1d();
    if (accepts != replies || busy) $fatal(1, "TMA-1D response or CTA drain mismatch");
    test_stage = 3;
  end

  initial begin
    @(posedge rst_n);
    while (test_stage != 3) @(negedge clk);
    check_phase_wait();
    if (accepts != replies || busy) $fatal(1, "PHASE_WAIT response or final CTA drain mismatch");
    test_stage = 4;
  end

  initial begin
    @(posedge rst_n);
    forever begin
      while (!bg_tma_req) @(negedge clk);
      bg_tma_done = 1'b0;
      serve_tma(bg_tma_gbase, bg_tma_lbase, bg_tma_lines, bg_tma_loff, bg_tma_second);
      bg_tma_done = 1'b1;
      while (bg_tma_req) @(negedge clk);
    end
  end
endmodule

`default_nettype wire
