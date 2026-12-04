// Instruction memory for NutCore's critical-word-first SimpleBus cache refill.
module kernel_tb;
  localparam logic [31:0] ResetVector = 32'h8000_0000;
  bit clock;
  logic reset = 1'b1;
  always #1 clock = ~clock;

  logic request_valid;
  logic [31:0] request_addr;
  logic [3:0] request_cmd;
  logic [31:0] words [0:8191];
  logic [31:0] beat_addr;
  logic [3:0] beats_left;
  logic [63:0] response_data;
  logic [31:0] cycles;
  logic pass_target_seen;
  logic dm_req, dm_rsp_ready;
  logic [31:0] dm_addr, dm_addr_q;
  logic [3:0] dm_cmd, dm_left;
  logic [7:0] dm_mask;
  logic [63:0] dm_data, dram [0:32767];
  logic dm_write;
  logic mmio_req, mmio_pending, mmio_write, mmio_rsp_ready;
  logic [31:0] mmio_addr;
  logic [3:0] mmio_cmd;
  logic [7:0] mmio_mask;
  bit test_mmio;
  string filename, dram_filename;
  int unsigned max_cycles;
  bit trace_dma;
  initial begin
    test_mmio = $test$plusargs("test_mmio");
    trace_dma = $test$plusargs("trace_dma");
    if (!$value$plusargs("image=%s", filename)) $fatal(1, "missing +image");
    $readmemh(filename, words);
    if ($value$plusargs("dram=%s", dram_filename)) $readmemh(dram_filename, dram);
    if (!$value$plusargs("max_cycles=%d", max_cycles)) max_cycles = 100000;
    repeat (8) @(negedge clock);
    reset = 1'b0;
  end

  always_comb begin
    response_data = {words[{beat_addr[14:3], 1'b1}],
                     words[{beat_addr[14:3], 1'b0}]};
  end

  // Data memory handles SimpleBus single-word accesses and cache-line refills.
  always_ff @(posedge clock) begin
    if (reset) begin
      dm_left <= '0;
      dm_write <= 1'b0;
      dm_addr_q <= '0;
    end else if (dm_req && dm_left == 4'd0) begin
      if (!(dm_cmd inside {4'd0, 4'd1, 4'd2})) $fatal(1, "unexpected data command %0d", dm_cmd);
      dm_left <= dm_cmd == 4'd2 ? 4'd8 : 4'd1;
      dm_write <= dm_cmd == 4'd1;
      dm_addr_q <= dm_addr;
      if (dm_addr < 32'h10000000 || dm_addr >= 32'h10040000)
        $fatal(1, "bad data address %x", dm_addr);
      if (trace_dma && dm_cmd != 4'd1)
        $display("OB4_DRAM_READ cycle=%0d addr=%08h cmd=%0d", cycles, dm_addr, dm_cmd);
      if (dm_cmd == 4'd1) begin
        for (int byte_idx = 0; byte_idx < 8; byte_idx++) begin
          if (dm_mask[byte_idx])
            dram[dm_addr[17:3]][8*byte_idx +: 8] <= dm_data[8*byte_idx +: 8];
        end
        $display("OB4_DRAM_WRITE cycle=%d addr=%x mask=%x data=%x", cycles, dm_addr, dm_mask, dm_data);
      end
    end else if (dm_left != 4'd0 && dm_rsp_ready) begin
      if (trace_dma && !dm_write)
        $display("OB4_DRAM_BEAT cycle=%0d addr=%08h data=%016h", cycles, dm_addr_q, dram[dm_addr_q[17:3]]);
      dm_left <= dm_left - 4'd1;
      dm_addr_q <= {dm_addr_q[31:6], dm_addr_q[5:3] + 3'd1, 3'b0};
    end
  end
  // Fixed device response has distinct halfwords so widening a load is visible at WB.
  always_ff @(posedge clock) begin
    if (reset) begin
      mmio_pending <= 1'b0;
      mmio_write <= 1'b0;
    end else if (test_mmio && mmio_req && !mmio_pending) begin
      mmio_pending <= 1'b1;
      mmio_write <= mmio_cmd == 4'd1;
      $display("OB4_MMIO cycle=%0d cmd=%0d addr=%08x mask=%02x", cycles, mmio_cmd, mmio_addr, mmio_mask);
    end else if (mmio_pending && mmio_rsp_ready) mmio_pending <= 1'b0;
  end

  NutCore dut (
    .clock(clock),
    .reset(reset),
    .io_imem_mem_req_valid(request_valid),
    .io_imem_mem_req_ready(beats_left == 0),
    .io_imem_mem_req_bits_addr(request_addr),
    .io_imem_mem_req_bits_cmd(request_cmd),
    .io_imem_mem_resp_valid(beats_left != 0),
    .io_imem_mem_resp_bits_rdata(response_data),
    .io_imem_mem_resp_bits_cmd(beats_left == 1 ? 4'd6 : 4'd0),
    .io_dmem_mem_req_ready(dm_left == 4'd0),
    .io_dmem_mem_req_valid(dm_req),
    .io_dmem_mem_req_bits_addr(dm_addr),
    .io_dmem_mem_req_bits_cmd(dm_cmd),
    .io_dmem_mem_req_bits_wmask(dm_mask),
    .io_dmem_mem_req_bits_wdata(dm_data),
    .io_dmem_mem_resp_ready(dm_rsp_ready),
    .io_dmem_mem_resp_valid(dm_left != 4'd0),
    .io_dmem_mem_resp_bits_cmd(dm_write ? 4'd5 : (dm_left == 4'd1 ? 4'd6 : 4'd0)),
    .io_dmem_mem_resp_bits_rdata(dram[dm_addr_q[17:3]]),
    .io_mmio_req_valid(mmio_req),
    .io_mmio_req_ready(test_mmio && !mmio_pending),
    .io_mmio_req_bits_addr(mmio_addr),
    .io_mmio_req_bits_cmd(mmio_cmd),
    .io_mmio_req_bits_wmask(mmio_mask),
    .io_mmio_resp_valid(mmio_pending),
    .io_mmio_resp_ready(mmio_rsp_ready),
    .io_mmio_resp_bits_cmd(mmio_write ? 4'd5 : 4'd6),
    .io_mmio_resp_bits_rdata(64'hfedc_ba98_9654_3210),
    .io_frontend_req_valid(1'b0),
    .io_frontend_resp_ready(1'b1)
  );

  always_ff @(posedge clock) begin
    if (reset) begin
      cycles <= '0;
      beat_addr <= ResetVector;
      beats_left <= '0;
      pass_target_seen <= 1'b0;
    end else begin
      cycles <= cycles + 32'd1;
      if (request_valid && beats_left == 0) begin
        if (request_cmd != 4'd2 && request_cmd != 4'd0)
          $fatal(1, "unexpected instruction command %0d", request_cmd);
        if (request_addr < ResetVector || request_addr >= ResetVector + 32'h8000)
          $fatal(1, "fetch outside image at %h", request_addr);
        beat_addr <= {request_addr[31:3], 3'b0};
        beats_left <= request_cmd == 4'd2 ? 4'd8 : 4'd1;
        if (request_addr == ResetVector + 32'h5000)
          $fatal(1, "kernel selected the failure path");
        if (request_addr == ResetVector + 32'h4000)
          pass_target_seen <= 1'b1;
        if (pass_target_seen && request_addr == ResetVector + 32'h4080) begin
          $display("OB4_KERNEL_PASS cycle=%0d", cycles);
          $finish;
        end
      end
      if (beats_left != 0) begin
        beats_left <= beats_left - 4'd1;
        beat_addr <= {beat_addr[31:6], beat_addr[5:3] + 3'd1, 3'b0};
      end
      if (cycles == max_cycles) $fatal(1, "kernel timed out at fetch %h", beat_addr);
    end
  end
endmodule
