// Passive monitor. Cycle zero is the first rising edge out of reset, as at WBU.
module openbpu4_completion_monitor (
  input logic clk, rst_n, barrier_valid, barrier_ready,
  input logic req_valid, req_ready, cmd_ready,
  input logic [3:0] req_op,
  input logic [31:0][31:0] req_rs1, req_rs2,
  input logic rec_accept_valid, rec_accept_id, rec_retire_valid, rec_retire_id
);
  logic [63:0] cycle_q;
  always_ff @(posedge clk) begin
    if (!rst_n) cycle_q <= '0;
    else begin
      cycle_q <= cycle_q + 64'd1;
      if (barrier_valid && barrier_ready) $display("OB4_DONE cycle=%0d", cycle_q);
      if (rec_accept_valid) $display("OB4_ACCEPT cycle=%0d id=%0d", cycle_q, rec_accept_id);
      if (rec_retire_valid) $display("OB4_RETIRE cycle=%0d id=%0d", cycle_q, rec_retire_id);
      if (req_valid && (req_op == 4'd1) && !req_ready && !cmd_ready)
        $display("OB4_FULL cycle=%0d a=%08x b=%08x", cycle_q, req_rs1[0], req_rs2[0]);
    end
  end
endmodule

bind openbpu4_tc openbpu4_completion_monitor completion_monitor (
  .rec_accept_valid(u_backend.rec_accept_valid),
  .rec_accept_id(u_backend.rec_accept_id),
  .rec_retire_valid(u_backend.rec_retire_valid),
  .rec_retire_id(u_backend.rec_retire_id),
  .*
);

// Log accepted port transactions, independently of the dependency tracker.
module openbpu4_tmem_monitor
  import vbw_pkg::*;
(
  input logic clk, rst_n,
  input logic [TMEM_BANKS-1:0] tc_wr_ack_valid, tc_rd_req_valid, tc_rd_req_ready,
  input vbw_tc_wr_tag_t [TMEM_BANKS-1:0] tc_wr_ack_tag,
  input vbw_tc_rd_tag_t [TMEM_BANKS-1:0] tc_rd_req_tag,
  input logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0] tc_rd_req_addr
);
  logic [63:0] cycle_q;
  always_ff @(posedge clk) begin
    if (!rst_n) cycle_q <= '0;
    else begin
      cycle_q <= cycle_q + 64'd1;
      for (int bank = 0; bank < TMEM_BANKS; bank++) begin
        if (tc_wr_ack_valid[bank])
          $display("OB4_ACK cycle=%0d id=%0d slice=%0d row=%0d bank=%0d", cycle_q,
                   tc_wr_ack_tag[bank].rec_id, tc_wr_ack_tag[bank].slice_idx,
                   tc_wr_ack_tag[bank].row_in_grp, bank);
        if (tc_rd_req_valid[bank] && tc_rd_req_ready[bank] && tc_rd_req_tag[bank].kind == TC_RD_C)
          $display("OB4_CREAD cycle=%0d id=%0d addr=%0d bank=%0d", cycle_q,
                   tc_rd_req_tag[bank].rec_id, tc_rd_req_addr[bank], bank);
      end
    end
  end
endmodule

bind vbw_subsystem_top openbpu4_tmem_monitor tmem_monitor (.*);

// Passive register-window port monitor. Capture handshakes, including the
// backend store completion after the final write acknowledgement.
module openbpu4_window_monitor (
  input logic clk, rst_n, req_valid, req_ready, req_is_store,
  input logic [31:0] req_base,
  input logic st_beat_valid, st_beat_ready, ld_beat_valid, ld_beat_ready,
  input logic st_done_valid, st_done_ready,
  input logic [31:0] st_done_status,
  input logic [15:0] wr_req_valid, wr_req_ready, wr_ack_valid, wr_ack_ready,
  input logic [31:0][31:0] st_beat_data, ld_beat_data
);
  logic [63:0] cycle_q;
  always_ff @(posedge clk) begin
    if (!rst_n) cycle_q <= '0;
    else begin
      cycle_q <= cycle_q + 64'd1;
      if (req_valid && req_ready)
        $display("OB4_WIN cycle=%0d store=%0d base=%0d", cycle_q, req_is_store, req_base);
      if (st_beat_valid && st_beat_ready)
        $display("OB4_WDATA cycle=%0d data=%h", cycle_q, st_beat_data);
      if (ld_beat_valid && ld_beat_ready)
        $display("OB4_RDATA cycle=%0d data=%h", cycle_q, ld_beat_data);
      if (|(wr_req_valid & wr_req_ready))
        $display("OB4_WGRANT cycle=%0d mask=%h", cycle_q, wr_req_valid & wr_req_ready);
      if (|(wr_ack_valid & wr_ack_ready))
        $display("OB4_WACK cycle=%0d mask=%h", cycle_q, wr_ack_valid & wr_ack_ready);
      if (st_done_valid && st_done_ready)
        $display("OB4_WDONE cycle=%0d status=%h", cycle_q, st_done_status);
    end
  end
endmodule

bind vbw_tmem_window openbpu4_window_monitor window_monitor (.*);

// DMA descriptor, physical scratch write, operand read, and arithmetic edges.
module openbpu4_dma_monitor (
  input logic clk, rst_n,
  input logic copy_start, copy_busy, copy_write, copy_done, req_valid, req_ready,
  input logic [3:0] req_op,
  input logic [31:0] copy_src_addr,
  input logic [8:0] copy_dst_line, copy_write_line, smem_req_line,
  input logic [9:0] copy_num_lines,
  input logic [1023:0] copy_write_data,
  input logic smem_read, dot_issue_fire,
  input logic dot_rec,
  input logic [5:0] dot_slice
);
  bit trace_dma;
  initial trace_dma = $test$plusargs("trace_dma");
  logic [63:0] cycle_q;
  always_ff @(posedge clk) begin
    if (!rst_n) cycle_q <= '0;
    else if (trace_dma) begin
      cycle_q <= cycle_q + 64'd1;
      if (copy_start)
        $display("OB4_CPSTART cycle=%0d src=%08x dst=%08x lines=%0d",
                 cycle_q, copy_src_addr, {16'd0, copy_dst_line, 7'd0}, copy_num_lines);
      if (copy_write)
        $display("OB4_CPWRITE cycle=%0d line=%0d data=%h", cycle_q, copy_write_line, copy_write_data);
      if (copy_done)
        $display("OB4_CPDONE cycle=%0d", cycle_q);
      if (copy_busy && req_valid && !req_ready && (req_op inside {4'd5, 4'd8}))
        $display("OB4_CPHOLD cycle=%0d src=%08x dst=%08x",
                 cycle_q, copy_src_addr, {16'd0, copy_dst_line, 7'd0});
      if (smem_read)
        $display("OB4_SMREAD cycle=%0d line=%0d", cycle_q, smem_req_line);
      if (dot_issue_fire)
        $display("OB4_DOTISSUE cycle=%0d id=%0d slice=%0d", cycle_q, dot_rec, dot_slice);
    end
  end
endmodule

bind openbpu4_tc openbpu4_dma_monitor dma_monitor (
  .dot_issue_fire(u_backend.dot_issue_fire),
  .dot_rec(u_backend.dot_tag.rec_id),
  .dot_slice(u_backend.dot_tag.slice_idx),
  .*
);

// Trace accepted tagged descriptors, raw completion credits, wait/wake edges and visible phase.
module openbpu4_phase_monitor (
  input logic clk, rst_n, req_valid, req_ready, legal, wait_parked,
  input logic [3:0] req_op, effective_copy_tag, effective_mma_tag, mma_credit, copy_credit, warp_woke,
  input logic [1:0] req_wid,
  input logic [7:0] phase
);
  bit trace_phases;
  initial trace_phases = $test$plusargs("trace_phases");
  logic [63:0] cycle_q;
  logic [7:0] previous_phase_q;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      cycle_q <= '0;
      previous_phase_q <= '0;
    end else if (trace_phases) begin
      cycle_q <= cycle_q + 64'd1;
      previous_phase_q <= phase;
      if (req_valid && req_ready && (req_op inside {4'd1, 4'd5, 4'd8}))
        $display("OB4_TAG cycle=%0d op=%0d warp=%0d tag=%0h",
                 cycle_q, req_op, req_wid, (req_op == 4'd1) ? effective_mma_tag : effective_copy_tag);
      if (req_valid && req_ready && (req_op == 4'd14) && legal)
        $display("OB4_WAIT cycle=%0d warp=%0d parked=%0d", cycle_q, req_wid, wait_parked);
      for (int w = 0; w < 4; w++) begin
        if (warp_woke[w])
          $display("OB4_WAKE cycle=%0d warp=%0d", cycle_q, w);
      end
      if (mma_credit[3]) $display("OB4_CREDIT cycle=%0d op=1 slot=%0d", cycle_q, mma_credit[2:0]);
      if (copy_credit[3]) $display("OB4_CREDIT cycle=%0d op=8 slot=%0d", cycle_q, copy_credit[2:0]);
      if (phase != previous_phase_q) $display("OB4_PHASE cycle=%0d bits=%02h", cycle_q, phase);
    end
  end
endmodule

bind openbpu4_tc openbpu4_phase_monitor phase_monitor (.phase(u_phase.phase_q), .*);

// Sample the accepted LSU request before the data TLB translates its address.
// The downstream cache interface omits size, so a refill cannot prove widening.
module openbpu4_lsu_monitor (
  input logic clock, reset, io_in_req_valid, io_in_req_ready, vmEnable,
  input logic [38:0] io_in_req_bits_addr,
  input logic [2:0] io_in_req_bits_size,
  input logic [3:0] io_in_req_bits_cmd,
  input logic [7:0] io_in_req_bits_wmask
);
  bit enabled;
  initial enabled = $test$plusargs("trace_lsu");
  logic [63:0] cycle_q;
  always_ff @(posedge clock) begin
    if (reset) cycle_q <= '0;
    else begin
      cycle_q <= cycle_q + 64'd1;
      if (enabled && io_in_req_valid && io_in_req_ready)
        $display("OB4_LSU_REQ cycle=%0d vm=%0d cmd=%0d addr=%010x size=%0d mask=%02x",
                 cycle_q, vmEnable, io_in_req_bits_cmd, io_in_req_bits_addr,
                 io_in_req_bits_size, io_in_req_bits_wmask);
    end
  end
endmodule

bind SIMD_TLB openbpu4_lsu_monitor lsu_monitor (.vmEnable(vmEnable_0), .*);

// Observe the LSU store admission into the data cache, before cache service.
module openbpu4_lsu_store_monitor (
  input logic clk, rst, valid, ready,
  input logic [3:0] cmd,
  input logic [31:0] address,
  input logic [7:0] enables,
  input logic [63:0] data
);
  logic [63:0] cycle_q;
  bit enabled;
  initial enabled = $test$plusargs("trace_lsu");
  always_ff @(posedge clk) begin
    if (rst) cycle_q <= '0;
    else begin
      cycle_q <= cycle_q + 64'd1;
      if (enabled && valid && ready && (cmd == 4'd1))
        $display("OB4_LSU_STORE cycle=%0d addr=%08x mask=%02x data=%016x",
                 cycle_q, address, enables, data);
    end
  end
endmodule

bind L1D_Cache_simplebus openbpu4_lsu_store_monitor lsu_store_monitor (
  .clk(clock), .rst(reset),
  .valid(io_in_req_valid), .ready(io_in_req_ready),
  .cmd(io_in_req_bits_cmd), .address(io_in_req_bits_addr),
  .enables(io_in_req_bits_wmask), .data(io_in_req_bits_wdata)
);
