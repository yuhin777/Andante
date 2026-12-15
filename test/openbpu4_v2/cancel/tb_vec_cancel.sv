// Exercise the production vector, scalar window, bank arbitration and TMEM
// return pipeline. Abort is a synchronous reset at this boundary. CTA clear
// is only legal when drained.
module tb_vec_cancel import openbpu4_pkg::*; ();
  logic clk, rst_n, cta_clear;
  logic vec_cmd_valid, vec_cmd_ready, vec_busy, vec_done;
  vec_cmd_t vec_cmd;
  logic [4:0] vec_flags;
  logic [1:0] vec_slot_live;
  logic [3:0][511:0] valid_map_o;
  logic win_cmd_valid, win_cmd_ready, win_freg_rd_req_valid;
  win_cmd_t win_cmd;
  win_freg_rd_req_t win_freg_rd_req;
  logic [255:0] win_freg_rd_rsp_data;
  logic tmem_drained_o, win_drained_o;

  openbpu4_tensor #(
    .DOT_P(2), .ENABLE_K32(1'b1), .ENABLE_DIRECT(1'b1), .ENABLE_VEC(1'b1)
  ) dut (
    .mma_cmd_valid(1'b0), .mma_cmd_ready(), .mma_cmd('0), .mma_admit_fire(),
    .mma_admit_wid(), .mma_admit_rec(), .engine_done_mask(), .mma_any_live(),
    .win_qry_rg('0), .win_qry_col('0), .win_qry_is_ld16(1'b0),
    .mma_live_rd_overlap(), .mma_live_wr_overlap(), .tc_smem_rd_req_valid(),
    .tc_smem_rd_req_ready(1'b1), .tc_smem_rd_req(), .tc_smem_rd_rsp_valid(1'b0),
    .tc_smem_rd_rsp_ready(), .tc_smem_rd_rsp('0), .mma_valid_set_en(1'b0),
    .mma_valid_d_rg('0), .mma_valid_d_col('0), .mma_valid_n_code('0),
    .same_word_defer_o(), .vec_hazard(), .vec_active(), .vec_slot_wid(),
    .win_active_o(), .win_freg_wr_valid(), .win_freg_wr_ready(1'b1), .win_freg_wr(),
    .async_ireg_wr_valid(), .async_ireg_wr_ready(1'b1), .async_ireg_wr(),
    .win_freg_busy_o(), .win_ireg_busy_o(), .idx_fp4_beat_valid(1'b0),
    .idx_fp4_beat_ready(), .idx_fp4_beat('0), .idx_fp4_rsp_valid(), .idx_fp4_rsp(),
    .dot_empty_o(), .wide_beat_o(), .fp4_beat_o(), .d_ack_count_o(), .*
  );

  // Feed exact BF16 values through the synchronous scalar ST16 input. Each
  // restart changes every word to expose replies from a previous command.
  logic [3:0] generation;
  function automatic logic [15:0] sample(input int r, c);
    return {2'b01,generation,1'b0,3'(r),6'(c)};
  endfunction
  function automatic logic [127:0] packed_word(input int r, k);
    for (int i = 0; i < 8; ++i) packed_word[16*i+:16] = sample(r,8*k+i);
  endfunction
  always_ff @(posedge clk) if (win_freg_rd_req_valid) begin
    for (int r = 0; r < 8; ++r)
      win_freg_rd_rsp_data[32*r+:32] <=
          {sample(r,int'(win_cmd.col)+int'(win_freg_rd_req.freg_idx)),16'd0};
  end

  // Independent grant history, including the final outstanding SRAM access
  // on a kill edge. All bank grants here belong to the common window port.
  logic started;
  logic [15:0] read_g1, read_g2, write_g1, write_g2, write_g3;
  wire [15:0] reads = dut.win_rd_req_valid & dut.win_rd_req_ready;
  wire [15:0] writes = dut.win_wr_req_valid & dut.win_wr_req_ready;
  wire [15:0] acks = dut.win_wr_ack_valid;
  int read_count, write_count, ack_count;
  always_ff @(posedge clk) begin
    started <= 1'b1;
    if (started) begin
      assert (dut.tmem.mem.read_enable == read_g1 && dut.tmem.mem.write_enable == write_g1);
      assert (dut.win_rd_rsp_valid == read_g2 && acks == write_g3);
      assert (!dut.vec_rd_valid && vec_slot_live == '0 && vec_flags == '0);
      if (!rst_n) assert (!(|reads) && !(|writes) && !vec_done);
      if (vec_busy) begin
        assert (valid_map_o[1] == '0);
        assert (dut.vec_settled == (ack_count == 7 && acks == 16'h00ff));
        assert (vec_done == (rst_n && dut.vec_settled));
        if (|writes) begin
          assert (write_count < 8 && writes == (write_count[0] ? 16'h00ff : 16'hff00));
          for (int b = 0; b < 16; ++b) if (writes[b]) begin
            assert (dut.win_wr_req[b].addr == 8'(64 + write_count/2));
            assert (dut.win_wr_req[b].cell_en == 4'hf);
            assert (dut.win_wr_req[b].tag == {1'b1,5'(write_count)});
            assert (dut.win_wr_req[b].data == packed_word(b%8,write_count));
          end
        end
        if (|acks) begin
          assert (ack_count < 8 && acks == (ack_count[0] ? 16'h00ff : 16'hff00));
          for (int b = 0; b < 16; ++b)
            if (acks[b]) assert (dut.win_wr_ack[b] == {1'b1,5'(ack_count)});
        end
      end else assert (!dut.vec_settled && !vec_done);
    end
    read_g1 <= rst_n ? reads : '0;
    read_g2 <= rst_n ? read_g1 : '0;
    write_g1 <= rst_n ? writes : '0;
    write_g2 <= rst_n ? write_g1 : '0;
    write_g3 <= rst_n ? write_g2 : '0;
    if (!rst_n || !vec_busy) begin
      read_count <= 0;
      write_count <= 0;
      ack_count <= 0;
    end else begin
      read_count <= read_count + $countones(reads);
      write_count <= write_count + int'(|writes);
      ack_count <= ack_count + int'(|acks);
    end
  end

  int clocks;
  task automatic tick;
    #1;
    clk = 1'b1;
    #1;
    clk = 1'b0;
    #1;
    ++clocks;
    assert (clocks < 2500) else $fatal(1,"timeout");
  endtask

  task automatic start_pack;
    generation++;
    for (int i = 0; i < 4; ++i) begin
      assert (win_cmd_ready);
      win_cmd = {3'd0,5'd0,2'd1,2'd0,9'(16*i)};
      win_cmd_valid = 1'b1;
      tick();
      win_cmd_valid = 1'b0;
      while (!win_drained_o || !tmem_drained_o) tick();
    end
    assert (valid_map_o == 2048'hffff_ffff_ffff_ffff && vec_cmd_ready);
    vec_cmd_valid = 1'b1;
    tick();
    vec_cmd_valid = 1'b0;
    assert (vec_busy && reads == 16'h00ff);
  endtask

  task automatic check_empty;
    assert (!vec_busy && !vec_done && !dut.vec_settled && valid_map_o == '0);
    assert (win_drained_o && tmem_drained_o && acks == '0 && dut.win_rd_rsp_valid == '0);
  endtask

  typedef enum int {Read, Write, PenultimateAck, BeforeFinalAck, FinalAck} stop_t;
  task automatic cancel(input stop_t point);
    start_pack();
    case (point)
      Read: tick(); // The previous bank group reaches the SRAM at reset.
      Write: while (!(|writes)) tick();
      PenultimateAck: while (ack_count != 6 || !(|acks)) tick();
      BeforeFinalAck: while (write_g2 != 16'h00ff || write_count != 8) tick();
      FinalAck: while (ack_count != 7 || !(|acks)) tick();
    endcase
    if (point == Read) assert (reads == 16'hff00 && read_g1 == 16'h00ff);
    if (point == Write) assert (writes == 16'hff00);
    if (point == PenultimateAck) assert (acks == 16'hff00);
    if (point == BeforeFinalAck) assert (acks == '0);
    assert (vec_done == (point == FinalAck));
    rst_n = 1'b0;
    #1;
    assert (!vec_done && vec_busy && dut.vec_settled == (point == FinalAck));
    if (point == FinalAck) assert (acks == 16'h00ff && dut.tmem.vec_done);
    tick();
    rst_n = 1'b1;
    check_empty();
    $display("PASS reset at %s",point.name());
  endtask

  initial begin
    clk = 0;
    clocks = 0;
    rst_n = 0;
    cta_clear = 0;
    generation = 0;
    vec_cmd = '0;
    vec_cmd.rd = 5'd1;
    vec_cmd.op = 3'd3;
    vec_cmd.mode = 1'b1;
    vec_cmd.y = 11'd512;
    vec_cmd_valid = 0;
    win_cmd_valid = 0;
    win_cmd = '0;
    tick();
    rst_n = 1;
    check_empty();
    cancel(Read);
    cancel(Write);
    cancel(PenultimateAck);
    cancel(BeforeFinalAck);
    cancel(FinalAck);
    start_pack();
    while (!vec_done) tick();
    assert (read_count == 128 && write_count == 8 && ack_count == 7 && acks == 16'h00ff);
    tick();
    assert (!vec_busy && !vec_done && vec_cmd_ready && win_drained_o && tmem_drained_o);
    assert (valid_map_o[1] == 512'hffff_ffff && valid_map_o[0] == 512'hffff_ffff_ffff_ffff);
    cta_clear = 1;
    tick();
    cta_clear = 0;
    repeat (4) begin
      check_empty();
      tick();
    end
    $display("PASS vector fixed TMEM final ACK, publication and restart (%0d clocks)",clocks);
    $finish;
  end
endmodule
