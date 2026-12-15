// Decode before funct7 is reduced to the router transaction. The command
// peer can deliver a reply before, with, or after completion and wake.
module tb_v2_simt import openbpu4_pkg::*; #(
  parameter bit ATTENTION_ONLY = 1'b0,
  parameter bit ENABLE_VEC = 1'b1,
  parameter bit ENABLE_FOLD = 1'b1
) ();
  logic clk = 0, rst_n = 0;
  logic pause_i, cancel_i, async_ireg_wr_valid, async_ireg_wr_ready;
  async_ireg_wr_t async_ireg_wr;
  logic [7:0] req_valid, req_ready, rsp_valid, rsp_ready;
  custom2_req_t [7:0] req;
  custom2_sync_rsp_t [7:0] rsp;
  logic [7:0] warp_waiting_i, warp_woke_i, vec_owners;
  logic vec_publish;
  logic [4:0] vec_flags;
  logic fault_now_o;
  logic [3:0] error_o;
  logic [63:0] bad_addr_o;
  logic lsu_smem_req_valid, lsu_gmem_req_valid, lsu_smem_rsp_valid, lsu_smem_rsp_ready;
  lsu_smem_req_t lsu_smem_req;
  lsu_smem_rsp_t lsu_smem_rsp;
  logic [12:0] fetch_o;
  logic [31:0] instr_i, rom [16];
  logic cta_close_req_o;
  localparam logic [31:0] end_warp = 32'h00e0_007b;
  always_ff @(posedge clk) instr_i <= rom[fetch_o[3:0]];
  always_ff @(posedge clk) if (rst_n) begin
    assert (fault_now_o == (|error_o));
    if (dut.exec_q && !dut.bad_pc) assert (dut.insn == rom[dut.pc[5:2]]);
  end

  openbpu4_simt_core #(.SHARE_PES(ATTENTION_ONLY), .ATTENTION_ONLY(ATTENTION_ONLY), .ENABLE_VEC(ENABLE_VEC), .ENABLE_FOLD(ENABLE_FOLD)) dut (
    .ddr_bytes_i(64'h4000000), .vec_wid(3'd0),
    .lsu_smem_store_inflight_o(), .lsu_gmem_store_inflight_o(), .cta_active_o(),
    .cta_close_ack_i(1'b0), .lsu_smem_req_ready(1'b1),
    .win_freg_wr_valid(1'b0), .win_freg_wr_ready(), .win_freg_wr('0),
    .win_freg_rd_req_valid(1'b0), .win_freg_rd_req('0), .win_freg_rd_rsp_data(),
    .win_freg_busy_i('0), .win_ireg_busy_i('0),
    .lsu_gmem_req_ready(1'b1), .lsu_gmem_req(), .lsu_gmem_rsp_valid(1'b0),
    .lsu_gmem_rsp_ready(), .lsu_gmem_rsp('0), .idle_o(),
    .fence_issue_o(), .amo_issue_o(), .amo_global_o(), .amo_wid_o(), .amo_fn_o(),
    .amo_op_o(), .amo_done_i(1'b0), .amo_result_i('0), .lsu_idle_o(), .*
  );

  int cycles;
  task automatic tick;
    #4 clk = 1;
    #4 clk = 0;
    #1;
    cycles++;
    if (cycles > 20000) $fatal(1, "SIMT timeout at pc=%h insn=%h", dut.pc, dut.insn);
  endtask
  task automatic reset_core;
    rst_n = 0;
    pause_i = 0;
    cancel_i = 0;
    async_ireg_wr_valid = 0;
    async_ireg_wr = '0;
    lsu_smem_rsp_valid = 0;
    lsu_smem_rsp = '0;
    req_ready = '1;
    rsp_valid = '0;
    rsp = '0;
    warp_waiting_i = 0;
    warp_woke_i = 0;
    vec_owners = 0;
    vec_publish = 0;
    vec_flags = 0;
    repeat (2) tick();
    rst_n = 1;
  endtask
  function automatic logic [31:0] custom(input int f7, fn, rd = 6);
    return {7'(f7),5'd0,5'd0,3'(fn),5'(rd),7'h5b};
  endfunction
  task automatic decode;
    bit command, shuffle;
    for (int f = 0; f < 128; ++f) begin
      for (int sub = 0; sub < 8; ++sub) begin
        rom[0] = custom(f,sub);
        reset_core();
        repeat (2) tick();
        command = f <= 1 || (f == 3 && ((ENABLE_FOLD && sub == 1) ||
                    (ENABLE_VEC && sub >= 2 && sub <= 4)));
        shuffle = f == 2 && sub < 4;
        if (req_valid !== 8'(command) || dut.issue !== (command || shuffle) ||
            fault_now_o !== !(command || shuffle) ||
            error_o !== (command || shuffle ? 4'd0 : 4'd4) || bad_addr_o !== IramBase)
          $fatal(1, "CUSTOM-2 %0d/%0d request=%h issue=%b error=%h", f,sub,req_valid,dut.issue,error_o);
        if (command) begin
          assert (req[0] == {2'(f),3'(sub),5'd6,8'hff,2'b11,128'd0});
        end
      end
    end
  endtask

  // An unrelated X return must not delay a command. An offer held
  // across pause can drain, but a fresh command cannot start there.
  task automatic command_drain;
    custom2_req_t held;
    rom[0] = custom(1,7);
    reset_core();
    req_ready = 0;
    async_ireg_wr_valid = 1;
    async_ireg_wr = {3'd0,5'd19,8'hff,{8{64'h9876}}};
    repeat (2) tick();
    assert (async_ireg_wr_ready && dut.x_wbu_valid && dut.x_we && !dut.wb_stall);
    assert (req_valid == 1 && !dut.issue);
    held = req[0];
    tick();
    pause_i = 1;
    async_ireg_wr_valid = 0;
    repeat (3) begin
      #1;
      assert (req_valid == 1 && req[0] == held && !dut.issue);
      tick();
    end
    req_ready = 1;
    #1;
    assert (dut.issue && req_valid == 1 && req[0] == held);
    tick();
    assert (dut.pending_q == 1 && req_valid == 0);
    cancel_i = 1;
    async_ireg_wr_valid = 1;
    #1;
    assert (dut.x_wbu_valid && !dut.x_we && !dut.f_we);
    tick();
    reset_core();
    repeat (2) tick();
    assert (dut.pending_q == 0 && !dut.cmd_hold_q && req_valid == 1);
    pause_i = 1;
    #1;
    assert (req_valid == 0 && !dut.issue);
  endtask

  task automatic boot;
    rom[0] = 32'h00100093;     // addi x1,x0,1
    rom[1] = 32'h00c0807b;     // START_WARP x1
    reset_core();
  endtask
  task automatic stranded_slot;
    boot();
    rom[2] = end_warp;
    vec_owners = 1;
    repeat (4) tick();
    assert (fault_now_o && error_o == 4 && bad_addr_o == IramBase+64'd8 &&
            !dut.issue && !cta_close_req_o && !req_valid[0]);
  endtask

  task automatic stranded_pre_cta;
    // A direct jump can terminate a launch before START_WARP. A retained
    // slot makes arrival at DonePc illegal even on this implicit exit.
    rom[0] = 32'h0000_406f;  // jal x0, +0x4000
    reset_core();
    vec_owners = 1;
    repeat (5) tick();
    assert (dut.exec_q && dut.pc == DonePc && !dut.cta_q && dut.retired_q[0] == 1);
    assert (fault_now_o && error_o == 4 && bad_addr_o == DonePc && !dut.idle_o &&
            !dut.issue && !cta_close_req_o && req_valid == 0);
    tick();
    assert (!dut.idle_o && !cta_close_req_o && dut.retired_q[0] == 1);
    // The identical PC sequence terminates normally without a live slot.
    reset_core();
    repeat (5) tick();
    assert (dut.exec_q && dut.pc == DonePc && error_o == 0 && !dut.issue);
    tick();
    assert (dut.idle_o && !cta_close_req_o && dut.retired_q[0] == 1);
  endtask

  task automatic check_x(input int addr, input logic [63:0] value);
    if (dut.gen_rf[0].x_mem[addr] !== value)
      $fatal(1,"x%0d got %h expected %h",addr,dut.gen_rf[0].x_mem[addr],value);
  endtask

  // Poison the reply bus after a single transfer. WAIT returns one and
  // needs a separate wake. Only nonzero destinations compete for X.
  task automatic command_status(input logic [31:0] status, input bit park = 0,
                                input logic [4:0] rd = 31);
    rom[0] = custom(1,park ? 4 : 3,int'(rd));
    rom[1] = 32'h0000_0013;
    reset_core();
    repeat (2) tick();
    assert (req_valid == 1 && req[0].rd == rd && dut.issue);
    tick();
    warp_waiting_i = 8'(park);
    rsp_valid = 1;
    rsp[0] = {3'd0,rd,1'b0,park,status};
    #1;
    assert (rsp_ready[0] && dut.pending_q == 1 && !dut.x_we && !dut.issue);
    tick();
    rsp_valid = 0;
    rsp[0] = {3'd0,5'd12,2'b10,32'hbad0_cafe};
    if (park) begin
      #1;
      assert (dut.pending_q == 1 && !dut.x_we && !dut.issue);
      tick();
      warp_woke_i = 1;
      #1;
      assert (!dut.x_we && dut.retire[0] == (rd == 0));
      tick();
      warp_woke_i = 0;
      warp_waiting_i = 0;
    end
    if (rd != 0) begin
      async_ireg_wr = {3'd0,5'd19,8'hff,{8{64'h9876}}};
      async_ireg_wr_valid = 1;
      #1;
      assert (dut.retire_x_req == 1 && dut.retire_x_grant == 0 &&
              async_ireg_wr_ready && dut.x_we && dut.x_waddr == 19);
      tick();
      async_ireg_wr_valid = 0;
      #1;
      assert (dut.retire_x_grant == 1 && dut.x_we && dut.x_waddr == {3'd0,rd} &&
              dut.x_wmask == '1 && dut.x_wdata === {8{{32'd0,status}}});
      tick();
      check_x(int'(rd),{32'd0,status});
    end
    #1;
    assert (dut.pending_q == 0 && dut.retired_q[0] == 1 && !dut.x_we);
  endtask

  // Bit 5 changes the offset source from I-immediate 0 to S-immediate 1.
  // Fetch both instructions at the same PC with an identical legal base.
  task automatic memory_fault;
    localparam logic [31:0] load = 32'h0001_a083;  // lw x1,0(x3)
    localparam logic [31:0] store = 32'h0001_a0a3; // sw x0,1(x3)
    assert ((load ^ store) == 32'h20);
    for (int i = 0; i < 2; ++i) begin
      rom[0] = 32'h0800_01b7; // lui x3,0x8000
      rom[1] = i == 0 ? load : store;
      rom[2] = 32'h0000_0013;
      reset_core();
      repeat (3) tick();
      assert (dut.exec_q && dut.pc == IramBase+64'd4 && dut.insn == rom[1] &&
              dut.a == {8{SmemBase}} && dut.retired_q[0] == 1);
      pause_i = 1;
      #1;
      assert (!fault_now_o && error_o == 0 && !dut.issue && !dut.mem_issue);
      tick();
      assert (dut.exec_q && !fault_now_o && error_o == 0 && !dut.issue &&
              !lsu_smem_req_valid && !lsu_gmem_req_valid);
      pause_i = 0;
      #1;
      if (i == 0) begin
        assert (!fault_now_o && error_o == 0 && bad_addr_o == IramBase+64'd4 &&
                dut.issue && dut.mem_issue && req_valid == 0);
        tick();
        assert (lsu_smem_req_valid && !lsu_gmem_req_valid && !lsu_smem_req.is_write &&
                lsu_smem_req.lane_mask == 8'hff && lsu_smem_req.addr == '0 &&
                lsu_smem_req.size == {8{2'd2}} && dut.retired_q[0] == 2);
        tick();
        assert (!lsu_smem_req_valid && lsu_smem_rsp_ready);
        lsu_smem_rsp = {8'hff,{8{64'h8000_1234}}};
        lsu_smem_rsp_valid = 1;
        tick();
        lsu_smem_rsp_valid = 0;
        check_x(1,64'hffff_ffff_8000_1234);
      end else begin
        assert (fault_now_o && error_o == 2 && bad_addr_o == SmemBase+64'd1 &&
                !dut.issue && !dut.mem_issue && req_valid == 0);
        tick();
        assert (!lsu_smem_req_valid && !lsu_gmem_req_valid && dut.retired_q[0] == 1 &&
                dut.pc == IramBase+64'd4 && !fault_now_o && error_o == 0);
      end
    end
  endtask
  task automatic parked(input int order);
    logic [4:0] rd;
    custom2_req_t held;
    rd = order == 1 ? 5'd0 : 5'd6;
    boot();
    rom[2] = custom(3,2,int'(rd));
    rom[3] = 32'h001023f3;     // csrr x7,fflags
    rom[4] = 32'h30002473;     // csrr x8,mstatus
    rom[5] = end_warp;
    req_ready = 0;
    while (req_valid == 0) tick();
    held = req[0];
    repeat (3) begin
      tick();
      assert (req_valid == 1 && req[0] == held && !dut.issue);
    end
    pause_i = 0;
    cancel_i = 0;
    async_ireg_wr_valid = 0;
    async_ireg_wr = '0;
    req_ready = '1;
    tick();
    assert (dut.pending_q == 1);
    warp_waiting_i = 1;
    rsp[0] = {3'd0,rd,2'b01,32'd0};
    vec_flags = 5'h15;
    for (int i = 0; i < 6; ++i) begin
      rsp_valid = 8'(i == (order == 1 ? 5 : 0));
      vec_publish = i == (order == 0 ? 5 : 0);
      warp_woke_i = 8'(vec_publish);
      #1;
      assert (dut.pending_q == 1 && !dut.issue && rsp_ready[0]);
      tick();
      if (vec_publish) warp_waiting_i = 0;
      if (order == 2) break;
    end
    rsp_valid = 0;
    warp_woke_i = 0;
    vec_publish = 0;
    if (rd != 0) begin
      assert (dut.pending_q == 1 && dut.retired_q[0] == 2);
      #1;
      assert (dut.retire_x_grant == 1 && dut.x_we && dut.x_waddr == 6);
      tick();
    end
    assert (dut.pending_q == 0 && dut.retired_q[0] == 3);
    while (!cta_close_req_o) tick();
    assert (dut.retired_q[0] == 6 && dut.fcsr_q[0] == 8'h15 && dut.fs_q[0] == 3);
    check_x(7,64'h15);
    check_x(8,64'h6000);
    if (rd != 0) check_x(6,0);
  endtask

  task automatic divide_program;
    boot();
    rom[2] = 32'h00300113;  // addi x2,x0,3
    rom[3] = {7'h68,5'd0,5'd1,3'd0,5'd1,7'h53}; // fcvt.s.w f1,x1
    rom[4] = {7'h68,5'd0,5'd2,3'd0,5'd3,7'h53}; // fcvt.s.w f3,x2
    rom[5] = {7'h0c,5'd3,5'd1,3'd0,5'd2,7'h53}; // fdiv.s f2,f1,f3
  endtask

  // ST16 consumes f0..f15. The real divider owns f2 through the writeback
  // edge. An early offer could capture a stale register window in the router.
  task automatic command_hazard;
    bit retried, writeback;
    divide_program();
    rom[6] = custom(0,7);
    retried = 0;
    while (!(dut.fp_start && dut.rd == 2)) tick();
    tick();
    do begin
      writeback = dut.fp_done && dut.fp_accept && dut.fp_dst_q.rd == 2;
      assert (dut.f_busy[2] && req_valid == 0 && !dut.issue && !dut.cmd_hold_q && !fault_now_o);
      if (dut.exec_q) begin
        assert (dut.insn == rom[6] && dut.hazard);
        retried = 1;
      end
      tick();
    end while (!writeback);
    assert (retried && !dut.f_busy[2]);
    while (!dut.exec_q) tick();
    assert (dut.issue && req_valid == 1 && !fault_now_o &&
            req[0] == {2'd0,3'd7,5'd6,8'hff,2'b11,128'd0});
    tick();
    assert (dut.pending_q == 1 && req_valid == 0 && dut.retired_q[0] == 6);
  endtask

  task automatic concurrent_flags;
    divide_program();
    rom[6] = custom(3,4);
    rom[7] = 32'h001023f3;
    rom[8] = end_warp;
    while (req_valid == 0) tick();
    tick();
    assert (dut.pending_q == 1 && dut.fp_busy);
    warp_waiting_i = 1;
    rsp_valid = 1;
    rsp[0] = {3'd0,5'd6,2'b01,32'd0};
    tick();
    rsp_valid = 0;
    while (!(dut.fp_done && dut.fp_accept && dut.fp_dst_q.rd == 2)) begin
      assert (!dut.issue && dut.pending_q == 1);
      tick();
    end
    // Publish NV|OF on the same edge on which 1/3 contributes NX.
    assert (dut.flags == 5'h01 && dut.fp_result[0][31:0] == 32'h3eaa_aaab);
    vec_publish = 1;
    vec_flags = 5'h14;
    warp_woke_i = 1;
    tick();
    vec_publish = 0;
    warp_woke_i = 0;
    warp_waiting_i = 0;
    assert (dut.fcsr_q[0] == 8'h15 && dut.pending_q == 1);
    tick();
    assert (dut.pending_q == 0);
    while (!cta_close_req_o) tick();
    check_x(7,64'h15);
    assert (dut.retired_q[0] == 9);
  endtask

  // Check consecutive issue, pause stability and recovery from a branch
  // whose two younger IRAM words would fault or enqueue a command.
  task automatic pipeline;
    rom[0] = 32'h0010_0093; // addi x1,x0,1
    for (int i = 1; i < 9; ++i) rom[i] = 32'h0010_8093;
    rom[9] = 32'h0000_0663; // beq x0,x0,+12
    rom[10] = '1;
    rom[11] = custom(1,7);
    rom[12] = 32'h0010_8113; // addi x2,x1,1
    reset_core();
    repeat (2) tick();
    for (int i = 0; i < 10; ++i) begin
      assert (dut.issue && dut.pc == IramBase + 64'(i)*4 && dut.insn == rom[i]);
      tick();
    end
    check_x(1,9);
    repeat (2) begin
      assert (!dut.issue && !fault_now_o && req_valid == 0 && !dut.x_we);
      tick();
    end
    assert (dut.issue && dut.insn == rom[12]);
    tick();
    check_x(2,10);
    assert (dut.retired_q[0] == 11);
  endtask

  // A single warp can saturate a two-batch serializer. Each transfer
  // writes a distinct F destination. A dependent move checks the drain.
  task automatic shared_fp_cadence;
    int starts, previous;
    starts = 0;
    previous = 0;
    boot();
    for (int i = 0; i < 10; ++i)
      rom[2+i] = {7'h78,5'd0,5'd1,3'd0,5'(i),7'h53}; // fmv.w.x fi,x1
    rom[12] = 32'he004_85d3; // fmv.x.w x11,f9
    rom[13] = end_warp;
    while (!cta_close_req_o) begin
      if (dut.fp_start && dut.pc < IramBase+64'd48) begin
        assert (dut.pc == IramBase + 64'd8 + 64'(starts)*4);
        if (starts != 0) assert (cycles - previous == 2);
        previous = cycles;
        starts++;
      end
      tick();
    end
    assert (starts == 10 && dut.retired_q[0] == 14 && !dut.fp_busy);
    check_x(11,64'd1);
  endtask

  task automatic profile;
    logic [31:0] unsupported [11];
    unsupported = '{
      32'h0200_4033, 32'h0200_1033, 32'h0200_003b, 32'h03ff_8f33, // DIV, MULH, MULW, MUL
      32'h0000_302f, 32'h0000_000f,               // AMOADD.D, FENCE
      32'h0000_3007, 32'h0000_3027,               // FLD, FSD
      32'h0200_0053, 32'h4010_0053, 32'h0200_0043 // FADD.D, FCVT.S.D, FMADD.D
    };
    foreach (unsupported[i]) begin
      rom[0] = unsupported[i];
      reset_core();
      repeat (2) tick();
      assert (fault_now_o && error_o == 4 && !dut.issue && !dut.mem_issue &&
              !dut.fp_start && !dut.mul_start && !dut.div_start && !dut.amo_issue_o && !dut.x_we && !dut.f_we);
    end
    rom[0] = 32'h0050_0093;
    rom[1] = 32'h00c0_807b;
    reset_core();
    repeat (3) tick();
    assert (fault_now_o && error_o == 4 && !dut.issue && !dut.cta_q);
    // All lane counts fit the physical file. They must also agree.
    rom[0] = 32'hc000_00b3; // lane_id x1
    rom[1] = 32'h0010_f093; // andi x1,x1,1
    rom[2] = 32'h0010_8093; // addi x1,x1,1
    rom[3] = 32'h00c0_807b; // start_warp x1
    reset_core();
    repeat (5) tick();
    assert (dut.a[0] == 1 && dut.a[1] == 2 && !dut.command.rs1_uniform);
    assert (fault_now_o && error_o == 4 && !dut.issue && !dut.cta_q);
    // Exercise every physical bank and the highest legal destination.
    rom[0] = 32'h0040_0093;
    rom[1] = 32'h00c0_807b;
    rom[2] = 32'h00e0_2ff3; // csrr x31, thread base
    rom[3] = 32'h01ff_8f93; // addi x31,x31,31
    rom[4] = 32'h01ff_8f33; // add x30,x31,x31
    rom[5] = 32'hf00f_0fd3; // fmv.w.x f31,x30
    rom[6] = 32'he00f_8ed3; // fmv.x.w x29,f31
    rom[7] = end_warp;
    reset_core();
    while (!cta_close_req_o) tick();
    for (int w = 0; w < 4; ++w) begin
      check_x(w*32+29, (64'(w)*8+31)*64'd2);
      assert (dut.retired_q[w] == (w == 0 ? 8 : 6));
    end
  endtask

  initial begin
    cycles = 0;
    if (ATTENTION_ONLY) begin
      profile();
      shared_fp_cadence();
    end
    pipeline();
    decode();
    memory_fault();
    command_hazard();
    command_drain();
    command_status(0);
    command_status(1);
    command_status('1);
    command_status(1,1);
    command_status(1,1,0);
    if (!ATTENTION_ONLY) command_status(32'h8123_4567);
    if (ENABLE_VEC) begin
      stranded_slot();
      stranded_pre_cta();
      for (int i = 0; i < 3; ++i) parked(i);
      concurrent_flags();
    end
    $display("PASS SIMT all 1024 CUSTOM-2 encodings, vector=%b folded=%b attention=%b, LW/SW fault and ST16 hazard",
             ENABLE_VEC,ENABLE_FOLD,ATTENTION_ONLY);
    $finish;
  end
endmodule
