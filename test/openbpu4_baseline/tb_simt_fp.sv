// Exercise the scheduler, synchronous fetch, two RF write ports and FP
// return path. Only the memory, router and atomic peers are testbench models.
module tb_simt_fp import openbpu4_pkg::*; #(
  parameter bit ENABLE_FOLD = 1'b0, parameter bit SHARE_PES = 1'b0
);
  typedef logic [31:0] insn_t;
  typedef logic [4:0] reg_t;
  typedef logic [63:0] word_t;
  typedef logic [7:0][63:0] lanes_t;
  localparam insn_t EndWarp = 32'h00e0_007b;
  localparam word_t Two = 64'h4000_0000_0000_0000;
  localparam word_t Inf = 64'h7ff0_0000_0000_0000;

  logic clk = 0, rst_n = 0, cancel_i = 0, pause_i, cta_close_ack_i;
  always #5 clk = !clk;
  logic [12:0] fetch_o;
  logic [3:0] error_o;
  logic [63:0] bad_addr_o;
  logic [7:0] req_valid, rsp_valid;
  custom2_sync_rsp_t [7:0] rsp;
  logic cta_close_req_o, cta_active_o, amo_issue_o, amo_done_i;
  logic lsu_smem_req_valid, lsu_smem_rsp_valid, lsu_smem_rsp_ready;
  logic lsu_gmem_req_valid, lsu_gmem_rsp_valid, lsu_gmem_rsp_ready;
  lsu_smem_req_t lsu_smem_req;
  lsu_smem_rsp_t lsu_smem_rsp;
  lsu_gmem_rsp_t lsu_gmem_rsp;
  logic win_freg_wr_valid, win_freg_wr_ready, async_ireg_wr_valid, async_ireg_wr_ready;
  win_freg_wr_t win_freg_wr;
  async_ireg_wr_t async_ireg_wr;
  logic [7:0][15:0] win_freg_busy_i;
  logic [7:0][31:1] win_ireg_busy_i;
  insn_t rom [0:8191], instr_i;
  always_ff @(posedge clk) instr_i <= rom[fetch_o];

  openbpu4_simt_core #(.ENABLE_FOLD(ENABLE_FOLD), .SHARE_PES(SHARE_PES)) dut (
    .vec_owners('0), .vec_publish(1'b0), .vec_wid('0), .vec_flags('0),
    .ddr_bytes_i(64'h10000), .req_ready('1), .req(), .rsp_ready(),
    .warp_waiting_i('0), .warp_woke_i('0), .lsu_smem_store_inflight_o(),
    .lsu_gmem_store_inflight_o(), .lsu_smem_req_ready(1'b1), .lsu_gmem_req_ready(1'b1),
    .lsu_gmem_req(), .win_freg_rd_req_valid(1'b0), .win_freg_rd_req('0),
    .win_freg_rd_rsp_data(), .idle_o(), .fence_issue_o(), .amo_global_o(),
    .amo_wid_o(), .amo_fn_o(), .amo_op_o(), .amo_result_i({8{64'hcafe}}), .lsu_idle_o(), .fault_now_o(), .*
  );

  int pos;
  function automatic insn_t addi(input reg_t d, a, input logic [11:0] imm);
    return {imm, a, 3'd0, d, 7'h13};
  endfunction

  function automatic insn_t csr(input logic [11:0] addr, input reg_t d,
                                input logic [2:0] fn = 2, input reg_t s = 0);
    return {addr, s, fn, d, 7'h73};
  endfunction

  function automatic insn_t fp(input logic [4:0] op, input reg_t d, a, b = 0,
                               input logic [2:0] rm = 0);
    return {op, 2'b01, b, a, rm, d, 7'h53};
  endfunction

  function automatic insn_t madd(input reg_t d, a, b, c);
    return {c, 2'b01, b, a, 3'd0, d, 7'h43};
  endfunction

  task automatic emit(input insn_t insn);
    rom[pos] = insn;
    pos++;
  endtask

  task automatic start_cta(input int warps);
    emit(addi(31, 0, 12'(warps)));
    emit({12'h00c, 5'd31, 3'd0, 5'd0, 7'h7b});
  endtask

  task automatic reset_core;
    rst_n = 0;
    cancel_i = 0;
    pause_i = 0;
    cta_close_ack_i = 0;
    amo_done_i = 0;
    rsp_valid = 0;
    rsp = '0;
    lsu_smem_rsp_valid = 0;
    lsu_gmem_rsp_valid = 0;
    win_freg_wr_valid = 0;
    async_ireg_wr_valid = 0;
    win_freg_busy_i = '0;
    win_ireg_busy_i = '0;
    pos = 0;
    repeat (2) @(negedge clk);
    rst_n = 1;
  endtask

  // Read the actual lane memories only after the CTA has drained.
  logic [7:0] probe;
  lanes_t xr, fr;
  for (genvar l = 0; l < 8; ++l) begin : gen_probe
    assign xr[l] = dut.gen_rf[l].x_mem[probe];
    assign fr[l] = dut.gen_rf[l].f_mem[probe];
  end

  task automatic check(input bit is_f, input reg_t r, input word_t want,
                       input logic [2:0] w = 0);
    probe = {w, r};
    #1;
    for (int l = 0; l < 8; ++l)
      if ((is_f ? fr[l] : xr[l]) !== want)
        $fatal(1, "warp %0d lane %0d %s%0d got %h want %h", w, l, is_f ? "f" : "x",
               r, is_f ? fr[l] : xr[l], want);
  endtask

  // Check issue against pre-edge state, including the accepting edge of a
  // return. Even x0 must keep its flags and FS update live until acceptance.
  logic [7:0][31:0] px, pf;
  logic [7:0][7:0] overtakers;
  logic [7:0] saw_wait;
  int live[8], peak, starts, returns;
  bit inversion, expect_fault;
  always @(posedge clk) begin
    if (!rst_n) begin
      px = '0;
      pf = '0;
      overtakers = '0;
      saw_wait = '0;
      foreach (live[w]) live[w] = 0;
      peak = 0;
      starts = 0;
      returns = 0;
      inversion = 0;
    end else begin
      if (error_o != 0 && !expect_fault)
        $fatal(1, "unexpected error %d pc=%h insn=%h", error_o, dut.pc, dut.insn);
      // A warp waiting solely for capacity can be passed by each of its
      // seven peers at most once, even if vacancies appear intermittently.
      saw_wait |= dut.fp_wait_q;
      for (int w = 0; w < 8; ++w) begin
        if (!dut.fp_wait_q[w]) overtakers[w] = 0;
        else if (dut.fp_start && dut.wid != 3'(w)) begin
          assert (!overtakers[w][dut.wid])
            else $fatal(1, "warp %0d passed waiter %0d twice", dut.wid, w);
          overtakers[w][dut.wid] = 1;
        end
      end
      if (dut.issue) begin
        assert (dut.insn == rom[dut.pc[14:2]]);
        assert (!(dut.reads_a && px[dut.wid][dut.rs1]));
        assert (!(dut.reads_b && px[dut.wid][dut.rs2]));
        assert (!(dut.reads_fa && pf[dut.wid][dut.rs1]));
        assert (!(dut.reads_fb && pf[dut.wid][dut.rs2]));
        assert (!(dut.is_fp && dut.use_c && pf[dut.wid][dut.rs3]));
        assert (!(dut.writes_x && px[dut.wid][dut.rd]));
        assert (!(dut.writes_f && pf[dut.wid][dut.rd]));
        if (dut.end_warp || (dut.is_csr && dut.csr inside {12'h001,12'h002,12'h003,12'h300}))
          assert (live[dut.wid] == 0);
        if (dut.is_cmd && dut.funct7 == 0 && dut.fn >= 6) assert (!(|pf[dut.wid][15:0]));
        if (dut.is_fp) assert (dut.fp_start == (|dut.mask));
      end
      if (dut.fp_done && dut.fp_accept) begin
        automatic logic [2:0] w = dut.fp_dst_q.wid;
        automatic reg_t r = dut.fp_dst_q.rd;
        assert (live[w] > 0);
        if (dut.fp_dst_q.fp) begin
          assert (pf[w][r] && dut.f_we && dut.f_waddr == {w, r} &&
                  dut.f_wmask == dut.fp_dst_q.mask && dut.f_wdata == dut.fp_result);
          pf[w][r] = 0;
        end else if (r != 0) begin
          assert (px[w][r] && dut.x_we && dut.x_waddr == {w, r} &&
                  dut.x_wmask == dut.fp_dst_q.mask && dut.x_wdata == dut.fp_result);
          px[w][r] = 0;
        end
        if (!dut.fp_dst_q.fp && r == 6 && pf[w][0]) inversion = 1;
        live[w]--;
        returns++;
      end
      if (dut.fp_start) begin
        if (!dut.dst_int) pf[dut.wid][dut.rd] = 1;
        else if (dut.rd != 0) px[dut.wid][dut.rd] = 1;
        live[dut.wid]++;
        if (live[dut.wid] > peak) peak = live[dut.wid];
        starts++;
      end
      if (cta_close_req_o) assert (starts == returns && px == '0 && pf == '0);
      assert (!(dut.x_we && dut.x_waddr[4:0] == 0));
    end
  end

  task automatic closed;
    while (!cta_close_req_o) @(negedge clk);
    repeat (3) begin
      assert (cta_active_o && cta_close_req_o);
      @(negedge clk);
    end
  endtask

  initial begin
    repeat (100000) @(posedge clk);
    $fatal(1, "timeout pc=%h warp=%d issued=%0d returned=%0d", dut.pc, dut.wid, starts, returns);
  end

  task automatic dependencies;
    reset_core();
    start_cta(1);
    for (int n = 0; n <= 3; n++) begin
      emit(addi(1, 0, 12'(n)));
      emit(fp('h1a, reg_t'(n+8), 1)); // f8..f11 = 0..3, overwrite x1 after capture
    end
    emit(addi(30, 0, 255));
    emit(csr(2, 0, 5, 1));           // frm = RTZ, drain setup
    emit(fp(3, 0, 11, 10));          // f0 = 1.5
    emit(fp('h1c, 6, 10));           // fast FMV.X.D overtakes FDIV.D
    emit(madd(7, 9, 10, 0));         // RAW solely on rs3, f7 = 3.5
    emit(fp(3, 12, 10, 8));          // +inf and DZ
    emit(fp('h18, 13, 0, 0, 7));     // RTZ -> 1 and NX
    emit(addi(14, 13, 5));           // RAW from FP into ALU
    emit(fp('h18, 0, 12));           // invalid conversion to x0 still raises NV
    emit(csr(2, 15, 5, 3));          // order against all earlier flags, set RUP
    emit(fp('h18, 16, 0, 0, 7));     // RUP -> 2
    emit(csr(3, 17));                // frm = 3, NV | DZ | NX
    emit(csr(1, 18, 5, 0));          // clear flags
    emit(fp(3, 19, 9, 8));           // WAW slow producer raises DZ
    emit(fp('h04, 19, 10, 10));      // replace f19 with 2
    emit(fp('h18, 20, 19));
    emit(addi(20, 0, 7));            // X WAW against FCVT
    emit(csr('h300, 21, 1, 0));      // FS Dirty -> Off
    emit(csr('h300, 22));
    emit(csr('h00a, 0, 5, 0));       // empty-mask 0/0 must neither issue nor dirty FS
    emit(fp(3, 19, 8, 8));
    emit(csr('h00a, 0, 1, 1));       // x1 = 3, lanes 0 and 1 active
    emit(csr('h300, 23));
    emit(fp(3, 24, 9, 8));           // final instruction before END_WARP
    emit(EndWarp);
    emit(csr('h00a, 0, 1, 30));
    start_cta(2);
    emit(csr('h00a, 25));
    emit(csr(1, 26));
    emit(fp('h1a, 24, 0));           // overwrite same destination after CTA restart
    emit(EndWarp);
    closed();
    assert (peak >= 2 && inversion) else $fatal(1, "missing same-warp out-of-order return");
    check(1, 0, 64'h3ff8_0000_0000_0000);
    check(0, 6, Two);
    check(1, 7, 64'h400c_0000_0000_0000);
    check(1, 12, Inf);
    check(0, 14, 6);
    check(0, 15, 1);
    check(0, 16, 2);
    check(0, 17, 'h79);
    check(0, 18, 'h19);
    check(1, 19, Two);
    check(0, 20, 7);
    check(0, 21, 'h6000);
    check(0, 22, 0);
    probe = 23;
    #1;
    assert (xr[0] == 0 && xr[1] == 0);
    assert (dut.fcsr_q[0] == 8'h68 && dut.fs_q[0] == 3);
    @(negedge clk);
    cta_close_ack_i = 1;
    @(negedge clk);
    cta_close_ack_i = 0;
    assert (!cta_active_o && !cta_close_req_o);
    closed();
    for (int w = 0; w < 2; ++w) begin
      check(0, 25, 'hff, 3'(w));
      check(0, 26, w == 0 ? 8 : 0, 3'(w));
      check(1, 24, 0, 3'(w));
    end
  endtask

  task automatic collisions;
    int latency;
    reset_core();
    start_cta(1);
    emit(32'h0800_00b7);                    // x1 = SmemBase
    emit(fp('h1e, 7, 1));                   // f7 holds raw 0x08000000
    emit(fp('h1c, 8, 7));                   // x8 = f7
    emit({7'd0, 5'd0, 5'd1, 3'd3, 5'd9, 7'h2f}); // amoadd.d x9,x0,(x1)
    emit(addi(10, 8, 1));
    emit({7'd0, 5'd0, 5'd0, 3'd3, 5'd19, 7'h5b}); // READ x19
    emit(fp('h1c, 11, 7));
    emit(addi(12, 0, 24));
    emit(fp('h1c, 13, 7));
    emit({7'd0, 5'd0, 5'd0, 3'd2, 5'd14, 7'h5b}); // WAIT_MMA x14
    emit(addi(15, 14, 1));
    emit(EndWarp);
    while (!(dut.fp_start && dut.rd == 8)) @(negedge clk);
    latency = 0;
    do begin
      @(negedge clk);
      latency++;
    end while (!amo_issue_o);
    @(negedge clk);
    latency++;
    pause_i = 1;                            // cluster holds issue until AMO completes
    while (!dut.fp_done) begin
      @(negedge clk);
      latency++;
    end
    amo_done_i = 1;                         // pulse, no ready signal
    @(posedge clk);
    assert (dut.fp_x_req && !dut.fp_accept && dut.x_we && dut.x_waddr == 9);
    @(negedge clk);
    amo_done_i = 0;
    pause_i = 0;

    // Force a three-way X collision. One response stays pending while the
    // integer instruction retries, then both response owners must complete.
    while (!req_valid[0]) @(negedge clk);
    @(negedge clk);
    win_ireg_busy_i[0][19] = 1;
    rsp_valid[0] = 1;
    rsp[0] = {3'd0, 5'd19, 1'b1, 1'b0, 32'd0};
    @(negedge clk);
    rsp_valid = 0;
    while (!(dut.fp_start && dut.rd == 11)) @(negedge clk);
    @(negedge clk);
    pause_i = 1;
    repeat (latency-1) @(negedge clk);
    pause_i = 0;
    async_ireg_wr_valid = 1;
    async_ireg_wr = {3'd0, 5'd19, 8'hff, {8{64'h9876}}};
    @(posedge clk);
    assert (dut.fp_x_req && dut.async_req && dut.wb_stall && !dut.issue);
    for (int i = 0; i < 3; ++i) begin
      automatic bit accepted = async_ireg_wr_ready;
      @(negedge clk);
      if (accepted) begin
        async_ireg_wr_valid = 0;
        win_ireg_busy_i[0][19] = 0;
      end
      if (i == 0) assert (dut.issue && dut.rd == 12 && dut.x_waddr == 12);
      @(posedge clk);
    end
    assert (!async_ireg_wr_valid);

    // A live reply is captured while the older FP response wins X.
    while (!req_valid[0]) @(negedge clk);
    while (!dut.fp_x_req) @(negedge clk);
    rsp_valid[0] = 1;
    rsp[0] = {3'd0, 5'd14, 1'b0, 1'b0, 32'd0};
    @(posedge clk);
    assert (dut.fp_x_req && dut.fp_x_grant && !dut.retire_x_any && !dut.retire[0]);
    @(negedge clk);
    rsp_valid = 0;
    rsp[0] = '1;
    @(posedge clk);
    assert (dut.retire_x_grant[0] && dut.x_we && dut.x_waddr == 14 && dut.x_wdata == '0);
    closed();
    check(0, 8, SmemBase);
    check(0, 9, 'hcafe);
    check(0, 10, SmemBase + 1);
    check(0, 11, SmemBase);
    check(0, 12, 24);
    check(0, 13, SmemBase);
    check(0, 14, 0);
    check(0, 15, 1);
    check(0, 19, 'h9876);

    // Schedule the other warp's FMV.X.D to meet DIV at the X port. Use the
    // latency just observed, so changing the FP pipeline depth keeps coverage.
    reset_core();
    start_cta(2);
    emit(csr('h00e, 31));
    emit(32'h000f_8863);                    // beq x31,x0,+16
    emit(fp('h1e, 6, 31));                  // warp 1
    emit(fp('h1c, 16, 6));
    emit(EndWarp);
    emit({7'd1, 5'd0, 5'd0, 3'd4, 5'd9, 7'h33}); // warp 0: div x9,x0,x0
    emit(EndWarp);
    while (!dut.div_start) @(negedge clk);
    // Stop on the actual FMV.X.D slot. The older FMV.D.X is free to
    // complete while paused. Release exactly one FP latency before DIV.
    do @(negedge clk); while (!(dut.exec_q && dut.wid == 1 && dut.rd == 16));
    pause_i = 1;
    while (int'(dut.gen_div.divider.steps_q) > latency+1) @(negedge clk);
    pause_i = 0;
    while (!dut.div_done) @(negedge clk);
    assert (dut.fp_x_req && dut.div_x_req && (dut.fp_accept != dut.div_accept))
      else $fatal(1, "missed DIV/FP collision, latency %0d", latency);
    closed();
    check(0, 9, '1);
    check(0, 16, 8, 1);
  endtask

  task automatic window_lsu;
    reset_core();
    start_cta(1);
    emit(32'h0800_00b7);               // x1 = SmemBase
    emit(addi(2, 0, 1));
    emit(fp('h1a, 28, 2));             // f28 = 1
    emit(fp('h1a, 29, 0));             // f29 = 0
    emit(32'h0201_1113);               // x2 = DdrBase
    emit(fp(3, 0, 28, 29));            // LD16 must wait for the older f0
    emit({7'd0, 5'd0, 5'd0, 3'd6, 5'd23, 7'h5b});
    emit(fp(3, 20, 28, 29));           // high FPR can issue during LD16
    emit({12'd0, 5'd1, 3'd3, 5'd21, 7'h07}); // fld f21,0(x1)
    emit(fp('h1c, 22, 15));            // waits for last LD16 beat
    emit({7'd0, 5'd20, 5'd1, 3'd3, 5'd8, 7'h27}); // fsd f20,8(x1)
    emit(fp('h18, 24, 28));
    emit({12'd0, 5'd2, 3'd3, 5'd25, 7'h03}); // ld x25,0(x2)
    emit(addi(26, 23, 3));
    emit(EndWarp);
    while (!req_valid[0]) @(negedge clk);
    @(negedge clk);
    win_freg_busy_i[0] = '1;
    win_ireg_busy_i[0][23] = 1;
    rsp_valid[0] = 1;
    rsp[0] = {3'd0, 5'd23, 1'b1, 1'b0, 32'd0};
    @(negedge clk);
    rsp_valid = 0;
    while (!lsu_smem_req_valid) @(negedge clk);
    assert (!lsu_smem_req.is_write && pf[0][20]);
    while (!dut.fp_f_req) @(negedge clk);
    lsu_smem_rsp = {8'hff, {8{Two}}};
    lsu_smem_rsp_valid = 1;
    win_freg_wr_valid = 1;
    for (int i = 0; i < 16; ++i) begin
      win_freg_wr = {3'd0, 4'(i), 8'hff, 1'b1, {8{32'h4000_0000 + i}}};
      @(posedge clk);
      if (lsu_smem_rsp_valid)
        assert (lsu_smem_rsp_ready && dut.fp_f_req && dut.sm_f_req && dut.win_f_req);
      while (!win_freg_wr_ready) begin
        @(negedge clk);
        lsu_smem_rsp_valid = 0;
        @(posedge clk);
      end
      @(negedge clk);
      lsu_smem_rsp_valid = 0;
      win_freg_busy_i[0][i] = 0;
    end
    win_freg_wr_valid = 0;
    while (!lsu_smem_req_valid) @(negedge clk);
    assert (lsu_smem_req.is_write && lsu_smem_req.wdata == {8{Inf}});
    while (!lsu_gmem_req_valid) @(negedge clk);
    while (!dut.fp_x_req) @(negedge clk);
    lsu_gmem_rsp = {8'hff, {8{64'h1234}}};
    lsu_gmem_rsp_valid = 1;
    async_ireg_wr_valid = 1;
    async_ireg_wr = {3'd0, 5'd23, 8'hff, 512'd0};
    @(posedge clk);
    assert (lsu_gmem_rsp_ready && dut.fp_x_req && dut.gm_x_req && dut.async_req);
    while (!async_ireg_wr_ready) begin
      @(negedge clk);
      lsu_gmem_rsp_valid = 0;
      @(posedge clk);
    end
    @(negedge clk);
    lsu_gmem_rsp_valid = 0;
    async_ireg_wr_valid = 0;
    win_ireg_busy_i[0][23] = 0;
    closed();
    check(1, 0, 64'hffff_ffff_4000_0000);
    check(1, 20, Inf);
    check(1, 21, Two);
    check(0, 22, 64'hffff_ffff_4000_000f);
    check(0, 23, 0);
    check(0, 24, 1);
    check(0, 25, 'h1234);
    check(0, 26, 3);
  endtask

  task automatic multiply;
    reset_core();
    start_cta(1);
    emit(32'h0800_00b7);                    // x1 = SmemBase
    emit(addi(2, 0, 12'hffd));              // -3
    emit(addi(3, 0, 7));
    emit({7'd0, 5'd0, 5'd1, 3'd3, 5'd9, 7'h2f});
    emit({7'd1, 5'd3, 5'd2, 3'd0, 5'd4, 7'h33});
    emit({7'd1, 5'd3, 5'd4, 3'd0, 5'd5, 7'h3b});
    emit(addi(6, 5, 1));
    emit({7'd1, 5'd3, 5'd4, 3'd0, 5'd0, 7'h33});
    emit(addi(7, 0, 17));
    emit(csr('h00a, 0, 5, 5));              // lanes 0 and 2 only
    emit({7'd1, 5'd3, 5'd2, 3'd1, 5'd7, 7'h33});
    emit(EndWarp);
    // Inject a non-retryable port owner while the first product waits.
    while (!dut.mul_valid_q) @(negedge clk);
    amo_done_i = 1;
    @(posedge clk);
    assert (dut.amo_x_grant && !dut.mul_grant && !dut.issue && !dut.mul_start);
    @(negedge clk);
    amo_done_i = 0;
    @(posedge clk);
    assert (dut.mul_grant && dut.available && dut.x_waddr == 4);
    @(posedge clk);
    assert (dut.mul_start && dut.a[0] == -64'd21);
    @(posedge clk);
    assert (dut.mul_grant && dut.available && dut.x_waddr == 5);
    @(posedge clk);
    assert (dut.issue && dut.a[0] == -64'd147);
    closed();
    check(0, 9, 'hcafe);
    check(0, 6, -64'd146);
    probe = 7;
    #1;
    for (int i = 0; i < 8; ++i)
      assert (xr[i] == (i inside {0, 2} ? '1 : 64'd17));
  endtask

  task automatic cancel_product;
    reset_core();
    start_cta(1);
    emit(addi(2, 0, 6));
    emit(addi(3, 0, 17));
    emit({7'd1, 5'd2, 5'd2, 3'd0, 5'd3, 7'h33});
    emit(EndWarp);
    while (!dut.mul_valid_q) @(negedge clk);
    cancel_i = 1;
    @(posedge clk);
    assert (rst_n && dut.mul_grant && !dut.x_we);
    @(negedge clk);
    reset_core();
    assert (!dut.mul_valid_q && !dut.x_we);
    check(0, 3, 17);
  endtask

  task automatic fault_reset;
    reset_core();
    start_cta(1);
    emit(fp('h1a, 7, 0));           // f7 = 0
    emit(fp(3, 0, 7, 7));           // invalid, still in flight at fault
    emit(fp(3, 1, 7, 7));
    emit(fp('h18, 2, 7, 0, 5));     // reserved rounding mode
    expect_fault = 1;
    while (error_o == 0) @(negedge clk);
    assert (error_o == 4 && bad_addr_o == IramBase + 20 && live[0] == 2 &&
            !dut.fp_start && !dut.issue && !cta_close_req_o);
    expect_fault = 0;
    reset_core();                     // synchronous local reset as on cluster abort
    start_cta(1);
    emit(fp('h1a, 0, 0));
    emit(fp('h1a, 1, 0));
    repeat (32) emit(addi(0, 0, 0)); // outlast both canceled divides
    emit(csr(3, 3));
    emit(EndWarp);
    closed();
    assert (starts == 2 && returns == 2);
    check(1, 0, 0);
    check(1, 1, 0);
    check(0, 3, 0);
  endtask

  // Saturate the eight slots with independent divides, then check every
  // warp's results. Alternating divisors distinguish adjacent destinations.
  task automatic saturate;
    int issued[8];
    bit full, overlap;
    int max_live;
    logic [7:0] nested;
    reset_core();
    start_cta(8);
    emit(csr('h00e, 16));
    emit(addi(16, 16, 8));
    emit(addi(17, 0, 2));
    emit(fp('h1a, 30, 16));
    emit(fp('h1a, 31, 17));
    emit(fp(3, 0, 30, 31));
    emit(32'h00c0_007b);            // nested START_WARP x0 must only advance the PC
    for (int r = 1; r < 16; ++r) emit(fp(3, reg_t'(r), 30, r[0] ? 30 : 31));
    emit(EndWarp);
    foreach (issued[w]) issued[w] = 0;
    full = 0;
    max_live = 0;
    overlap = 0;
    nested = '0;
    while (!cta_close_req_o) begin
      @(negedge clk);
      if (dut.issue && dut.start_warp && cta_active_o) begin
        assert (!nested[dut.wid]);
        nested[dut.wid] = 1;
        for (int w = 0; w < 8; ++w)
          if (dut.wid != 3'(w) && pf[w][0]) overlap = 1;
      end
      if (dut.fp_start && dut.funct7 == 7'h0d) issued[dut.wid]++;
      if (starts - returns > max_live) max_live = starts - returns;
      if (starts - returns == 8) begin
        full = 1;
        assert (!dut.fp_start);
      end
    end
    assert ((&nested) && overlap) else $fatal(1, "nested START_WARP drained peer divides");
    // The FPGA divider accepts one warp per eight clocks. With a
    // 42-cycle latency it can overlap six requests including the input.
    assert ((SHARE_PES ? max_live == 6 : full) && (&saw_wait) &&
            starts == 8 * 18 && returns == starts)
      else $fatal(1, "peak=%0d waiters=%h issued=%0d returned=%0d", max_live, saw_wait, starts, returns);
    for (int w = 0; w < 8; ++w) begin
      assert (issued[w] == 16);
      for (int r = 0; r < 16; ++r)
        check(1, reg_t'(r), $realtobits($itor(r[0] ? 1 : 4*(w+1))), 3'(w));
    end
  endtask

  // Keep all operands small, nonnegative and integral. This makes integer
  // arithmetic an exact, independent oracle for the mixed RV64D stream.
  int mx[64][8], mf[64][8];
  task automatic random_stream(input int unsigned seed);
    int unsigned state;
    logic [7:0] masks[8], active;
    reg_t a, b, d;
    state = seed;
    void'($urandom(state));
    reset_core();
    start_cta(8);
    emit(csr('h00e, 16));
    emit({7'h60, 10'b0, 3'd0, 5'd17, 7'h33}); // lane ID
    emit({7'd0, 5'd17, 5'd16, 3'd0, 5'd16, 7'h33});
    emit(addi(18, 0, 1));
    emit(fp('h1a, 8, 18));          // f8 = 1
    for (int r = 0; r < 8; r++) begin
      masks[r] = r == 0 ? 8'hff : (r == 1 ? 8'h00 : 8'($urandom()));
      emit(addi(reg_t'(24+r), 0, {4'd0, masks[r]}));
      if (r != 0) emit(addi(reg_t'(r), 16, 12'(r)));
      emit(fp('h1a, reg_t'(r), reg_t'(r)));
      for (int t = 0; t < 64; t++) begin
        mx[t][r] = r == 0 ? 0 : t + r;
        mf[t][r] = mx[t][r];
      end
    end
    for (int i = 0; i < 192; i++) begin
      automatic int unsigned v = $urandom();
      if (i % 8 == 0) begin
        active = masks[v[18:16]];
        emit(csr('h00a, 0, 1, {2'b11, v[18:16]}));
      end
      a = {2'd0, v[2:0]};
      b = {2'd0, v[5:3]};
      d = {2'd0, v[8:6]};
      case (v[11:9])
        0: emit(fp(0, d, a, 8));      // add one
        1: emit(fp(3, d, a, 8));      // divide by one
        2: emit(madd(d, 8, 8, a));
        3: emit(fp('h18, d, a));      // FCVT.W.D
        4: emit(fp('h1a, d, a));      // FCVT.D.W
        5: emit(addi(d, a, 3));
        6: emit(fp(5, d, a, b, 1));   // FMAX.D
        7: emit(fp(4, d, a, b));      // FSGNJ.D
      endcase
      for (int t = 0; t < 64; t++) if (active[t%8]) begin
        case (v[11:9])
          0, 2: mf[t][d[2:0]] = mf[t][a[2:0]] + 1;
          1, 7: mf[t][d[2:0]] = mf[t][a[2:0]];
          3: if (d != 0) mx[t][d[2:0]] = mf[t][a[2:0]];
          4: mf[t][d[2:0]] = mx[t][a[2:0]];
          5: if (d != 0) mx[t][d[2:0]] = mx[t][a[2:0]] + 3;
          6: mf[t][d[2:0]] = mf[t][a[2:0]] > mf[t][b[2:0]] ? mf[t][a[2:0]] : mf[t][b[2:0]];
        endcase
      end
    end
    emit(EndWarp);
    while (!cta_close_req_o) begin
      pause_i = ($urandom() % 8) == 0;
      @(negedge clk);
    end
    pause_i = 0;
    for (int w = 0; w < 8; ++w) begin
      assert (dut.fcsr_q[w] == 0 && dut.fs_q[w] == 3);
      for (int r = 0; r < 8; ++r) begin
        probe = {3'(w), reg_t'(r)};
        #1;
        for (int l = 0; l < 8; l++) begin
          automatic int t = 8*w+l;
          if ((r != 0 && xr[l] !== word_t'(mx[t][r])) ||
              fr[l] !== $realtobits($itor(mf[t][r])))
            $fatal(1, "seed=%0d thread=%0d r=%0d x=%h f=%h want x=%0d f=%0d", seed, t,
                   r, xr[l], fr[l], mx[t][r], mf[t][r]);
        end
      end
    end
    $display("PASS tb_simt_fp seed=%0d starts=%0d returns=%0d", seed, starts, returns);
  endtask

  initial begin
    int unsigned seed;
    if (!$value$plusargs("seed=%d", seed)) seed = 32'h5be2_44b9;
    cancel_product();
    multiply();
    dependencies();
    collisions();
    window_lsu();
    fault_reset();
    saturate();
    random_stream(seed);
    $finish;
  end
endmodule
