// One synchronous instruction memory. Load prepared operands over the normal
// window write port while the scheduler is paused, before counting cycles.
module tb_simt_perf import openbpu4_pkg::*; #(parameter bit ENABLE_IDX = 1'b0);
  logic clk = 0, rst_n = 0, pause = 1, seed_valid = 0;
  logic seed_ready, idle, close_req;
  logic [3:0] error;
  logic [12:0] fetch;
  logic [31:0] instr;
  logic [31:0] iram [0:8191];
  logic [255:0] seeds [0:127];
  win_freg_wr_t seed;
  always #1 clk = !clk;
  always_ff @(posedge clk) instr <= iram[fetch];

  openbpu4_simt_core #(
`ifdef BENCH_FP_TAG_BITS
    .FP_TAG_BITS(`BENCH_FP_TAG_BITS),
`endif
`ifdef BENCH_SHARED_PES
    .SHARE_PES(1'b1),
`endif
    .ENABLE_IDX(ENABLE_IDX)
  ) dut (
`ifdef BENCH_HAS_FAULT_NOW
    .fault_now_o(),
`endif
`ifdef BENCH_HAS_VEC
    .vec_owners('0), .vec_publish('0), .vec_wid('0), .vec_flags('0),
`endif
`ifdef BENCH_HAS_CANCEL
    .cancel_i(1'b0),
`endif
    .clk, .rst_n, .ddr_bytes_i('0), .req_valid(), .req_ready('0), .req(),
    .rsp_valid('0), .rsp_ready(), .rsp('0), .warp_waiting_i('0), .warp_woke_i('0),
    .lsu_smem_store_inflight_o(), .lsu_gmem_store_inflight_o(),
    .cta_active_o(), .cta_close_req_o(close_req), .cta_close_ack_i(close_req),
    .lsu_smem_req_valid(), .lsu_smem_req_ready('0), .lsu_smem_req(),
    .lsu_smem_rsp_valid('0), .lsu_smem_rsp_ready(), .lsu_smem_rsp('0),
    .win_freg_wr_valid(seed_valid), .win_freg_wr_ready(seed_ready), .win_freg_wr(seed),
    .win_freg_rd_req_valid('0), .win_freg_rd_req('0), .win_freg_rd_rsp_data(),
    .async_ireg_wr_valid('0), .async_ireg_wr_ready(), .async_ireg_wr('0),
    .win_freg_busy_i('0), .win_ireg_busy_i('0),
    .lsu_gmem_req_valid(), .lsu_gmem_req_ready('0), .lsu_gmem_req(),
    .lsu_gmem_rsp_valid('0), .lsu_gmem_rsp_ready(), .lsu_gmem_rsp('0),
    .fetch_o(fetch), .instr_i(instr), .idle_o(idle), .error_o(error), .bad_addr_o(),
    .pause_i(pause), .fence_issue_o(), .amo_issue_o(), .amo_global_o(),
    .amo_wid_o(), .amo_fn_o(), .amo_op_o(), .amo_done_i('0), .amo_result_i('0),
    .lsu_idle_o()
  );

  initial begin
    $readmemh("code.hex", iram);
    $readmemh("seeds.hex", seeds);
    repeat (4) @(negedge clk);
    rst_n = 1;
    seed_valid = 1;
    for (int i = 0; i < 128; ++i) begin
      seed = '{wid:i[6:4], freg_idx:i[3:0], lane_mask:8'hff, set_dirty_fs:1'b1, data32:seeds[i]};
      @(negedge clk);
      assert (seed_ready);
    end
    seed_valid = 0;
    pause = 0;
    for (int t = 0; t < 100000; ++t) begin
      @(posedge clk);
      if (error != 0) $fatal(1, "core error %0d at %h", error, dut.pc);
      if (idle) begin
        $display("END %0d", t);
        $finish;
        break;
      end
      // Emit writeback first to measure occupancy after both events on this edge.
      if (dut.fp_done && dut.fp_accept) begin
        if (dut.fp_dst_q.fp) begin
          assert (dut.f_we && dut.f_wmask == 8'hff &&
                  dut.f_waddr == {dut.fp_dst_q.wid, dut.fp_dst_q.rd});
        end else begin
          assert (dut.x_we && dut.x_wmask == 8'hff &&
                  dut.x_waddr == {dut.fp_dst_q.wid, dut.fp_dst_q.rd});
        end
        $display("W %0d %0d %0d %0d %h", t, dut.fp_dst_q.wid, dut.fp_dst_q.fp,
                 dut.fp_dst_q.rd, dut.fp_dst_q.fp ? dut.f_wdata : dut.x_wdata);
      end
      if (dut.fp_start)
        $display("S %0d %0d %h %h", t, dut.wid, dut.pc, instr);
      if (dut.exec_q && !dut.issue && !dut.done_pc)
        $display("STALL %0d %0d %0d", t, dut.hazard, dut.wb_stall);
      if (!dut.exec_q && !dut.available) $display("WAIT %0d", t);
    end
    if (!idle) $fatal(1, "timeout");
  end
endmodule
