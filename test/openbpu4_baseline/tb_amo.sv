// Drive the same one-hot, posted-store interface as the L1D and SMEM ports.
module tb_amo;
  import openbpu4_pkg::*;
  logic clk = 1'b0;
  always #5 clk = !clk;
  logic rst_n, cta_clear, start_i, global_i;
  logic [2:0] wid_i;
  logic [4:0] funct5_i;
  logic invalidate_global_i, invalidate_local_i, busy_o, done_o;
  logic [7:0][63:0] result_o;
  logic req_valid, req_ready, rsp_valid, rsp_ready;
  lsu_gmem_req_t op_i, req;
  lsu_gmem_rsp_t rsp;
  openbpu4_amo dut (.*);

  localparam logic [4:0] Lr = 2, Sc = 3;
  localparam logic [63:0] A = DdrBase + 64'h100, B = SmemBase + 64'h100;
  logic [63:0] mem [2];
  logic seed;
  logic [63:0] seed_data;
  int reads, writes;
  logic [7:0] seen;
  logic [2:0] delay_q;

  // Stall every request and delay each load response. The DUT must capture
  // its inputs once, then hold the current request until the accepting edge.
  assign req_ready = delay_q == 2;
  always_ff @(posedge clk) begin
    if (!rst_n || start_i) begin
      if (!rst_n) mem[0] <= 64'd123;
      else if (seed) mem[1] <= seed_data;
      reads <= 0;
      writes <= 0;
      seen <= '0;
      delay_q <= '0;
      rsp_valid <= 1'b0;
      rsp <= '0;
    end else begin
      if (req_valid) begin
        assert ($onehot(req.lane_mask) && busy_o && !rsp_valid);
        if (req_ready) begin
          delay_q <= '0;
          for (int i = 0; i < 8; i++) begin
            if (req.lane_mask[i]) begin
              logic ddr, word_op;
              logic [5:0] shift;
              ddr = req.addr[i][63:3] == A[63:3];
              word_op = req.size[i] == 2;
              shift = {req.addr[i][2], 5'b0};
              assert (ddr || req.addr[i][63:3] == B[63:3]);
              assert (word_op || req.size[i] == 3);
              assert (req.lane_mask >= seen) else $fatal(1, "out-of-order lane");
              seen <= req.lane_mask;
              if (req.is_write) begin
                writes <= writes + 1;
                if (word_op) mem[ddr][shift +: 32] <= req.wdata[i][31:0];
                else mem[ddr] <= req.wdata[i];
              end else begin
                reads <= reads + 1;
                rsp.lane_mask <= req.lane_mask;
                rsp.rdata[i] <= word_op ? {32'b0, mem[ddr][shift +: 32]} : mem[ddr];
              end
            end
          end
        end else delay_q <= delay_q + 1'b1;
      end else if (rsp_ready && !rsp_valid) begin
        rsp_valid <= 1'b1;
      end else if (rsp_valid && rsp_ready) begin
        rsp_valid <= 1'b0;
      end
    end
  end

  task automatic issue(input logic [4:0] fn, input logic [2:0] wid,
                       input logic [7:0] mask, input logic [63:0] addr,
                       input logic [1:0] size, input logic [63:0] data,
                       input int expected_writes, input logic split_words = 1'b0);
    assert (!busy_o);
    start_i = 1'b1;
    global_i = addr >= DdrBase;
    wid_i = wid;
    funct5_i = fn;
    op_i = '0;
    op_i.lane_mask = mask;
    op_i.addr = {8{addr}};
    op_i.size = {8{size}};
    op_i.wdata = {8{data}};
    if (split_words) begin
      op_i.addr[7] = addr + 64'd4;
      op_i.wdata[7] = data >> 32;
    end
    @(negedge clk);
    start_i = 1'b0;
    seed = 1'b0;
    op_i = '0;
    wid_i = '0;
    funct5_i = '0;
    global_i = 1'b0;
    while (!done_o) begin
      assert (busy_o);
      @(negedge clk);
    end
    assert (!busy_o && !req_valid && !rsp_valid);
    assert (reads == (fn == Sc ? 0 : $countones(mask)) && writes == expected_writes)
      else $fatal(1, "fn=%h wid=%d mask=%h reads=%d writes=%d", fn, wid, mask, reads, writes);
    for (int i = 0; i < 8; i++) if (!mask[i]) assert (result_o[i] == 0);
  endtask

  initial begin
    #30000;
    $fatal(1, "AMO timeout");
  end

  initial begin
    rst_n = 1'b0;
    start_i = 1'b0;
    cta_clear = 1'b0;
    invalidate_global_i = 1'b0;
    invalidate_local_i = 1'b0;
    repeat (2) @(negedge clk);
    rst_n = 1'b1;

    // -2 and 3 order differently under signed and unsigned comparison.
    for (int sz = 2; sz <= 3; sz++) begin
      for (int fn = 0; fn < 32; fn++) begin
        logic [63:0] expected;
        case (fn)
          0: expected = 1;
          1, 20, 24: expected = 3;
          4: expected = -64'd3;
          8: expected = '1;
          12: expected = 2;
          16, 28: expected = -64'd2;
          default: continue;
        endcase
        seed = 1'b1;
        seed_data = sz == 2 ? 64'h1234_5678_ffff_fffe : -64'd2;
        issue(fn[4:0], 6, 8'h80, A, sz[1:0], sz == 2 ? 64'hffff_ffff_0000_0003 : 3, 1);
        assert (result_o[7] == -64'd2);
        assert (mem[1] == (sz == 2 ? {32'h1234_5678, expected[31:0]} : expected))
          else $fatal(1, "AMO fn=%d size=%d got=%h", fn, sz, mem[1]);
      end
    end

    // Two lanes in one warp reserve adjacent words in a single instruction.
    seed = 1'b1;
    seed_data = 64'h8000_0000_0000_0001;
    issue(Lr, 5, 8'h81, A, 2, 0, 0, 1);
    assert (result_o[0] == 1 && result_o[7] == 64'hffff_ffff_8000_0000);
    issue(Sc, 5, 8'h81, A, 2, 64'h0000_0002_0000_0003, 2, 1);
    assert (result_o == 0 && mem[1] == 64'h0000_0002_0000_0003);

    // Sparse, conflicting lanes must read the preceding lane's new value.
    seed = 1'b1;
    seed_data = 64'hffff_fffe_0123_4567;
    issue(0, 3, 8'h89, A+4, 2, 1, 3);
    assert (result_o[0] == -64'd2 && result_o[3] == '1 && result_o[7] == 0);
    assert (mem[1] == 64'h0000_0001_0123_4567);
    issue(Lr, 3, 8'h89, A, 3, 0, 0);
    assert (result_o[7] == mem[1]);
    issue(Sc, 3, 8'h89, A, 3, 42, 1);
    assert (result_o[0] == 0 && result_o[3] == 1 && result_o[7] == 1 && mem[1] == 42);
    issue(Sc, 3, 1, A, 3, 43, 0);
    assert (result_o[0] == 1 && mem[1] == 42);

    // Adjacent W reservations coexist. A W store kills an overlapping D
    // reservation in a third warp, and a D store covers both halves.
    issue(Lr, 0, 1, A, 2, 0, 0);
    issue(Lr, 1, 1, A+4, 2, 0, 0);
    issue(Lr, 2, 1, A, 3, 0, 0);
    issue(Sc, 0, 1, A, 2, 9, 1);
    issue(Sc, 2, 1, A, 3, 8, 0);
    issue(Sc, 1, 1, A+4, 2, 7, 1);
    assert (mem[1] == 64'h0000_0007_0000_0009);
    issue(Lr, 1, 1, A+4, 2, 0, 0);
    issue(1, 0, 1, A, 3, 99, 1);
    issue(Sc, 1, 1, A+4, 2, 3, 0);

    // Failed SC consumes the reservation even on a width or address mismatch.
    issue(Lr, 4, 1, A, 3, 0, 0);
    issue(Sc, 4, 1, A, 2, 0, 0);
    issue(Sc, 4, 1, A, 3, 0, 0);
    issue(Lr, 4, 1, A, 2, 0, 0);
    issue(Sc, 4, 1, A+4, 2, 0, 0);
    issue(Sc, 4, 1, A, 2, 0, 0);

    // Each coarse invalidation is confined to its own aperture.
    for (int i = 0; i < 2; i++) begin
      issue(Lr, 7, 8'h80, A, 3, 0, 0);
      issue(Lr, 7, 8'h40, B, 3, 0, 0);
      invalidate_global_i = i == 0;
      invalidate_local_i = i == 1;
      @(negedge clk);
      invalidate_global_i = 0;
      invalidate_local_i = 0;
      issue(Sc, 7, 8'h80, A, 3, 100, i);
      assert (result_o[7] == 64'd1 - 64'(i));
      issue(Sc, 7, 8'h40, B, 3, 124, 1-i);
      assert (result_o[6] == 64'(i));
    end
    assert (mem[0] == 124 && mem[1] == 100);
    issue(Lr, 0, 1, A, 3, 0, 0);
    cta_clear = 1'b1;
    @(negedge clk);
    cta_clear = 1'b0;
    issue(Sc, 0, 1, A, 3, 0, 0);
    @(negedge clk);
    assert (!done_o && !busy_o);
    $display("PASS tb_amo");
    $finish;
  end
endmodule
