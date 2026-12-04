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
  string filename;
  initial begin
    if (!$value$plusargs("image=%s", filename)) $fatal(1, "missing +image");
    $readmemh(filename, words);
    repeat (8) @(negedge clock);
    reset = 1'b0;
  end

  always_comb begin
    response_data = {words[{beat_addr[14:3], 1'b1}],
                     words[{beat_addr[14:3], 1'b0}]};
  end

  // Zero the unused inputs. This program only accesses instruction memory.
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
    .io_dmem_mem_req_ready(1'b0),
    .io_dmem_mem_resp_valid(1'b0),
    .io_mmio_req_ready(1'b0),
    .io_mmio_resp_valid(1'b0),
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
          $fatal(1, "MAT4X4 selected the failure path");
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
      if (cycles == 32'd100000) $fatal(1, "kernel timed out at fetch %h", beat_addr);
    end
  end
endmodule
