module bf16_mma_tb;
  bit clk;
  logic rst_n;
  always #5 clk = ~clk;
  logic cmd_valid, cmd_ready, cmd_accumulate, done_valid, done_ready;
  logic [31:0] cmd_a_addr, cmd_b_addr, cmd_d_addr;
  logic mem_req_valid, mem_req_ready, mem_req_write, mem_rsp_valid, mem_rsp_ready;
  logic [31:0] mem_req_addr, mem_req_wdata, mem_rsp_rdata;
  allegro_lite_bf16_mma dut (.*);

  localparam int A = 17, B = 290, D = 588; // Word indices with gaps between tiles.
  logic [31:0] memory [1024];
  logic [31:0] expected [256];
  int cycle, reads, writes, respond_at;
  int final_stalls, acknowledge_at, retired;
  logic pending, final_store, awaiting_ack;
  logic [31:0] read_data;
  assign final_store = mem_req_valid && mem_req_write && mem_req_addr == 4*(D+255);
  assign mem_req_ready = (cycle % 7 inside {1, 2, 4, 5}) && (!final_store || final_stalls >= 5);
  // Model the Virgo bridge holding completion until the final Put gets its D ack.
  assign done_ready = !awaiting_ack;
  assign mem_rsp_valid = pending && cycle >= respond_at;
  assign mem_rsp_rdata = read_data;

  assert property (@(posedge clk) disable iff (!rst_n)
      mem_req_valid && !mem_req_ready |=> mem_req_valid &&
      $stable({mem_req_write, mem_req_addr, mem_req_wdata}));
  assert property (@(posedge clk) disable iff (!rst_n)
      done_valid && !done_ready |=> done_valid && !cmd_ready && !mem_req_valid);

  always @(posedge clk) begin
    if (!rst_n) begin
      cycle <= 0;
      reads <= 0;
      writes <= 0;
      pending <= 1'b0;
      awaiting_ack <= 1'b0;
      retired <= 0;
      final_stalls <= 0;
    end else begin
      cycle <= cycle + 1;
      if (final_store && !mem_req_ready) begin
        if (done_valid) $fatal(1, "done before final store was accepted");
        final_stalls <= final_stalls + 1;
      end
      if (final_store && mem_req_ready) begin
        awaiting_ack <= 1'b1;
        acknowledge_at <= cycle + 6;
        final_stalls <= 0;
      end
      if (awaiting_ack) begin
        if (!done_valid || done_ready || cmd_ready) $fatal(1, "completion lost before write ack");
        if (cycle == acknowledge_at) awaiting_ack <= 1'b0;
      end
      if (done_valid && done_ready) begin
        if (writes != 256*(retired+1)) $fatal(1, "premature completion");
        retired <= retired + 1;
      end
      if (cycle > 30000) $fatal(1, "timeout");
      if (mem_rsp_valid && mem_rsp_ready) pending <= 1'b0;
      if (mem_req_valid && mem_req_ready) begin
        int word_index;
        word_index = int'(mem_req_addr >> 2);
        if (pending || mem_req_addr[1:0] != 0) $fatal(1, "invalid memory request");
        if (mem_req_write) begin
          if (word_index != D + writes % 256) $fatal(1, "unordered D store at %h", mem_req_addr);
          memory[word_index] <= mem_req_wdata;
          writes <= writes + 1;
        end else begin
          if (!(word_index inside {[A:A+127], [B:B+127], [D:D+255]}))
            $fatal(1, "out-of-range read at %h", mem_req_addr);
          if (writes < 256 && word_index >= D) $fatal(1, "clear command read D");
          read_data <= memory[word_index];
          respond_at <= cycle + 1 + cycle % 4;
          pending <= 1'b1;
          reads <= reads + 1;
        end
      end
    end
  end

  initial begin
    rst_n = 0;
    cmd_valid = 0;
    repeat (2) @(negedge clk);
    rst_n = 1;
    for (int i = 0; i < 256; i++) memory[D+i] = 32'h7fc00000;
    for (int step = 0; step < 2; step++) begin
      $readmemh($sformatf("a%0d.hex", step), memory, A, A+127);
      $readmemh($sformatf("b%0d.hex", step), memory, B, B+127);
      $readmemh($sformatf("d%0d.hex", step), expected);
      if (!cmd_ready) $fatal(1, "command not accepted");
      cmd_valid = 1;
      cmd_a_addr = A*4;
      cmd_b_addr = B*4;
      cmd_d_addr = D*4;
      cmd_accumulate = step != 0;
      @(negedge clk);
      cmd_valid = 0;
      cmd_a_addr = '1;
      cmd_b_addr = '1;
      cmd_d_addr = '1;
      cmd_accumulate = !cmd_accumulate;
      while (!done_valid) begin
        if (cmd_ready) $fatal(1, "accepted a second MMA while busy");
        @(negedge clk);
      end
      if (writes != (step+1)*256 || reads != 256+step*512 || pending)
        $fatal(1, "incorrect transaction counts writes=%0d reads=%0d", writes, reads);
      for (int i = 0; i < 256; i++) begin
        if (memory[D+i] !== expected[i])
          $fatal(1, "step=%0d D[%0d,%0d]=%08h expected=%08h",
                 step, i/16, i%16, memory[D+i], expected[i]);
      end
      if (!awaiting_ack) $fatal(1, "missing final write ack delay");
      while (retired == step) @(negedge clk);
    end
    $display("PASS overwrite + accumulate: 512 FP32 outputs, %0d reads, %0d writes", reads, writes);
    $finish;
  end
endmodule
