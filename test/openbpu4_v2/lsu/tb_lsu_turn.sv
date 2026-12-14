// Three warps continuously contend for the SMEM port. Each load hits
// bank 0 in five rows. Real LSU and fabric timing, no external stalls.
module tb_lsu_turn import openbpu4_pkg::*; #(
  parameter bit ATTENTION_ONLY = 1'b1
) ();
  localparam logic [31:0] Load = 32'h0001_2003;
  localparam int Warmup = 64, Period = 13, Limit = Warmup + 64*Period;
  logic clk = 0, rst_n = 0;
  logic [12:0] fetch_o;
  logic [31:0] instr_i;
  logic lsu_smem_req_valid, lsu_smem_req_ready, lsu_smem_rsp_valid, lsu_smem_rsp_ready;
  lsu_smem_req_t lsu_smem_req;
  lsu_smem_rsp_t lsu_smem_rsp;
  logic [3:0] error_o;
  logic fault_now_o;
  logic [7:0] req_valid;
  logic lsu_gmem_req_valid, lsu_gmem_req_ready = 1;
  logic lsu_gmem_rsp_valid = 0, lsu_gmem_rsp_ready;
  lsu_gmem_req_t lsu_gmem_req;
  lsu_gmem_rsp_t lsu_gmem_rsp = '0;
  logic pause_i = 0, extra = 0, ddr_only = 0, tc_read = 0;

  // Match the synchronous instruction RAM. A speculative fetch of the
  // illegal word after JAL must never raise a fault.
  always_ff @(posedge clk) begin
    // The second loop starts four warps. W0 and W1 keep their SMEM
    // base unless all four target DDR. W2 and W3 use DDR at 4 GiB.
    if (extra && fetch_o >= 5) case (fetch_o)
      5: instr_i <= ddr_only ? 32'h0100_0213 : 32'h00e0_2273; // x4 = 16 or THREAD_BASEID
      6: instr_i <= 32'h0042_5213; // SRLI x4,x4,4
      7: instr_i <= 32'h0002_0663; // BEQ x4,x0,+12
      8: instr_i <= 32'h0010_0193; // ADDI x3,x0,1
      9: instr_i <= 32'h0201_9193; // SLLI x3,x3,32
      10: instr_i <= 32'h0031_0133;
      11: instr_i <= 32'h00af_d073;
      12: instr_i <= Load;
      13: instr_i <= 32'hffdf_f06f;
      default: instr_i <= '0;
    endcase else case (fetch_o)
      0: instr_i <= extra ? 32'h0040_0093 : 32'h0030_0093; // ADDI x1,x0,4 or 3
      1: instr_i <= 32'h00c0_807b; // START_WARP x1
      2: instr_i <= 32'hc000_0133; // LANE_ID x2
      3: instr_i <= 32'h0071_1113; // SLLI x2,x2,7
      4: instr_i <= 32'h0800_01b7; // LUI x3,0x8000
      5: instr_i <= 32'h0031_0133; // ADD x2,x2,x3
      6: instr_i <= 32'h00af_d073; // CSRWI SIMTMASK,31
      7: instr_i <= Load;          // LW x0,0(x2)
      8: instr_i <= 32'hffdf_f06f; // JAL x0,-4
      default: instr_i <= '0;
    endcase
  end

  openbpu4_simt_core #(
`ifndef TURN_T4
    .ATTENTION_ONLY(ATTENTION_ONLY),
`endif
    .SHARE_PES(1'b1)
  ) dut (
    .clk, .rst_n, .cancel_i(1'b0), .ddr_bytes_i(64'h4000000),
    .req_valid, .req_ready('1), .req(), .rsp_valid('0), .rsp_ready(), .rsp('0),
    .warp_waiting_i('0), .warp_woke_i('0), .vec_owners('0), .vec_publish(1'b0),
    .vec_wid('0), .vec_flags('0), .lsu_smem_store_inflight_o(), .lsu_gmem_store_inflight_o(),
    .cta_active_o(), .cta_close_req_o(), .cta_close_ack_i(1'b0),
    .lsu_smem_req_valid, .lsu_smem_req_ready, .lsu_smem_req,
    .lsu_smem_rsp_valid, .lsu_smem_rsp_ready, .lsu_smem_rsp,
    .win_freg_wr_valid(1'b0), .win_freg_wr_ready(), .win_freg_wr('0),
    .win_freg_rd_req_valid(1'b0), .win_freg_rd_req('0), .win_freg_rd_rsp_data(),
    .async_ireg_wr_valid(1'b0), .async_ireg_wr_ready(), .async_ireg_wr('0),
    .win_freg_busy_i('0), .win_ireg_busy_i('0),
    .lsu_gmem_req_valid, .lsu_gmem_req_ready, .lsu_gmem_req,
    .lsu_gmem_rsp_valid, .lsu_gmem_rsp_ready, .lsu_gmem_rsp,
    .fetch_o, .instr_i, .idle_o(), .fault_now_o, .error_o, .bad_addr_o(), .pause_i,
    .fence_issue_o(), .amo_issue_o(), .amo_global_o(), .amo_wid_o(), .amo_fn_o(), .amo_op_o(),
    .amo_done_i(1'b0), .amo_result_i('0), .lsu_idle_o()
  );
  openbpu4_smem_fabric fabric (
    .clk, .rst_n,
    .tc_smem_rd_req_valid(tc_read), .tc_smem_rd_req_ready(), .tc_smem_rd_req('0),
    .tc_smem_rd_rsp_valid(), .tc_smem_rd_rsp_ready(1'b1), .tc_smem_rd_rsp(),
    .tma_smem_wr_valid(1'b0), .tma_smem_wr_ready(), .tma_smem_wr_row('0),
    .tma_smem_wr_data('0), .tma_smem_wr_tag('0), .tma_smem_wr_ack_valid(), .tma_smem_wr_ack_tag(),
    .idx_smem_rd_req_valid(1'b0), .idx_smem_rd_req_ready(), .idx_smem_rd_req('0),
    .idx_smem_rd_rsp_valid(), .idx_smem_rd_rsp(),
    .idx_smem_wr_valid(1'b0), .idx_smem_wr_ready(), .idx_smem_wr('0),
    .idx_smem_wr_ack_valid(), .idx_store_o(),
    .lsu_smem_req_valid, .lsu_smem_req_ready, .lsu_smem_req,
    .lsu_smem_rsp_valid, .lsu_smem_rsp_ready, .lsu_smem_rsp,
    .smem_lsu_wr_drained_o(), .smem_drained_o()
  );

  // A periodic witness checks the fetch, execute and replay states.
  // Cycle counters and unused SRAM payload never feed this X0-only loop.
`ifndef TURN_T4
  typedef struct packed {
    logic [7:0][63:0] pc;
    logic [2:0] rr, wid, returning, owner;
    logic [12:0] slot_pc, return_pc;
    logic [31:0] slot_word, return_word;
    logic slot_valid, return_valid, request, ready, issue;
    logic [7:0] pending, remaining, returning_lanes;
  } observation_t;
  observation_t observation, samples [Period];
  assign observation = {dut.pc_q, dut.rr_q, dut.wid, dut.return_wid_q, dut.sm_dst.wid,
                        dut.slot_pc_q, dut.return_pc_q, dut.insn, instr_i,
                        dut.slot_valid_q, dut.return_valid_q, lsu_smem_req_valid, dut.sm_ready,
                        dut.mem_issue, dut.smem_port.pending_q, fabric.remaining_q, fabric.load_mask_q};
`endif

  task automatic tick;
    #4 clk = 1;
    #4 clk = 0;
    #1;
  endtask
`ifdef TURN_WAIT
  // The DDR peer exercises the real GMEM port with five disjoint lane
  // responses. It is a port fixture, without L1 or AXI timing assumptions.
  task automatic port_turns(input bit global_only);
    int accepted [4], fire, stop;
    logic [7:0] waiting;
    lsu_gmem_req_t held;
    bit stalled;
    rst_n = 0;
    extra = 1;
    ddr_only = global_only;
    lsu_gmem_req_ready = global_only;
    lsu_gmem_rsp_valid = 0;
    stalled = 0;
    fire = -10;
    stop = -1;
    for (int i = 0; i < 4; i++) accepted[i] = 0;
    repeat (2) tick();
    rst_n = 1;
    #1;
    for (int t = 0; t < Limit; t++) begin
      // First hold GMEM while SMEM makes progress. Pause the scheduler
      // with both queues contested, drain the issued requests and resume.
      if (!global_only && stop < 0 && stalled && accepted[0]+accepted[1] >= 4 &&
          |dut.sm_wait_q && |dut.gm_wait_q) begin
        stop = t;
        waiting = {dut.gm_wait_q[3:0],dut.sm_wait_q[3:0]};
        lsu_gmem_req_ready = 1;
      end
      // Occupy the SMEM read port until the second local warp has
      // actually competed. Release it as soon as the pause begins.
      tc_read = !global_only && stop < 0 && stalled && accepted[0]+accepted[1] >= 4;
      pause_i = stop >= 0 && t < stop+12;
      lsu_gmem_rsp_valid = t-fire >= 1 && t-fire <= 5;
      lsu_gmem_rsp.lane_mask = lsu_gmem_rsp_valid ? (8'd1 << (t-fire-1)) : 0;
      #1;
      assert (!fault_now_o && error_o == 0 && req_valid == 0 && dut.pending_q == 0);
      if (pause_i) begin
        assert (!dut.issue && waiting == {dut.gm_wait_q[3:0],dut.sm_wait_q[3:0]});
        if (t >= stop+8)
          assert (dut.lsu_idle_o && !lsu_smem_req_valid && !lsu_gmem_req_valid);
      end
      if (lsu_gmem_rsp_valid) assert (lsu_gmem_rsp_ready);
      if (stalled) assert (lsu_gmem_req_valid && lsu_gmem_req == held);
      stalled = lsu_gmem_req_valid && !lsu_gmem_req_ready;
      if (stalled) held = lsu_gmem_req;
      if (lsu_gmem_req_valid && lsu_gmem_req_ready) begin
        assert (t-fire > 5 && !lsu_gmem_req.is_write && lsu_gmem_req.lane_mask == 8'h1f);
        for (int l = 0; l < 5; l++)
          assert (lsu_gmem_req.addr[l] == DdrBase + (64'(l) << 7));
        fire = t;
      end
      if (dut.mem_issue) begin
        assert (dut.insn == Load && dut.wid < 4 && dut.global_addr == (global_only || dut.wid[1]));
        accepted[dut.wid[1:0]]++;
      end
      tick();
    end
    $display("PORTS ddr_only=%b pause_at=%0d issues=%p", global_only, stop, accepted);
    if (!global_only) assert (stop >= 0 && stop+12 < Limit);
    for (int i = 0; i < 4; i++)
      assert (accepted[i] >= 8) else $fatal(1, "No repeated service for W%0d", i);
  endtask
`endif

  int attempts [3], grants [3], previous [3], longest [3];
  int last_issue, age, owner, w;
  bit witness;
  initial begin
    witness = $test$plusargs("expect-starvation");
`ifdef TURN_T4
    assert (!witness);
`endif
    for (int i = 0; i < 3; i++) begin
      attempts[i] = 0;
      grants[i] = 0;
      previous[i] = 0;
      longest[i] = 0;
    end
    last_issue = -10;
    owner = 0;
    repeat (2) tick();
    rst_n = 1;
    #1;
    for (int t = 0; t < Limit; t++) begin
      assert (!fault_now_o && error_o == 0 && req_valid == 0 && !lsu_gmem_req_valid);
      age = t - last_issue;
      assert (lsu_smem_req_valid == (age == 1));
      if (lsu_smem_req_valid) begin
        assert (lsu_smem_req_ready && !lsu_smem_req.is_write &&
                lsu_smem_req.lane_mask == 8'h1f && int'(dut.sm_dst.wid) == owner);
        for (int l = 0; l < 5; l++)
          assert (lsu_smem_req.addr[l] == 16'(128*l) && lsu_smem_req.size[l] == 2);
      end
      assert (lsu_smem_rsp_valid == (age >= 2 && age <= 6));
      if (lsu_smem_rsp_valid)
        assert (lsu_smem_rsp_ready && lsu_smem_rsp.lane_mask == (8'd1 << (age-2)) &&
                int'(dut.sm_dst.wid) == owner);
      assert (dut.sm_ready == (age >= 6));
      w = int'(dut.wid);
      if (dut.exec_q && dut.insn == Load) begin
        assert (w < 3 && dut.mask == 8'h1f);
        attempts[w]++;
        if (t < Warmup) $display("TRY t=%0d w=%0d ready=%b accept=%b", t, w, dut.sm_ready, dut.mem_issue);
      end
      if (dut.mem_issue) begin
        assert (dut.exec_q && dut.insn == Load && dut.sm_ready);
        grants[w]++;
        if (t - previous[w] > longest[w]) longest[w] = t - previous[w];
        previous[w] = t;
        last_issue = t;
        owner = w;
      end
      if (t >= Warmup) begin
        assert (dut.active_q == 7 && !dut.x_we && !dut.f_we && !dut.fp_start);
`ifndef TURN_T4
        if (witness) begin
          if (t < Warmup + Period) samples[t-Warmup] = observation;
          else assert (observation == samples[(t-Warmup)%Period]);
        end
`endif
      end
      tick();
    end
    for (int i = 0; i < 3; i++) begin
      if (Limit-previous[i] > longest[i]) longest[i] = Limit-previous[i];
      $display("W%0d attempts=%0d grants=%0d max_gap=%0d", i, attempts[i], grants[i], longest[i]);
    end
    if (witness) begin
      assert (grants[0] >= 64 && grants[1] >= 64 && grants[2] == 0 && attempts[2] >= 64);
      $display("REPRODUCED W2 starvation, 64 repeated 13-cycle windows with fair SMEM service");
    end else begin
      // This is a regression bound on the short loop, not an ISA guarantee.
      for (int i = 0; i < 3; i++)
        assert (longest[i] <= 128) else $fatal(1, "W%0d made no bounded progress", i);
      $display("PASS bounded SMEM progress for all three warps");
`ifdef TURN_WAIT
      port_turns(1'b1);
      port_turns(1'b0);
      $display("PASS GMEM and independent SMEM turns, pause and drain");
`endif
    end
    $finish;
  end
endmodule
