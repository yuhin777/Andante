module tb_k32 import openbpu4_tensor_pkg::*; ();
  logic clk = 0, rst_n = 0;
  logic req_valid, req_ready, rsp_valid, block_short_o, empty_o;
  logic [1:0][255:0] a;
  logic [255:0] b;
  logic [1:0][31:0] c, d, expected;
  dot_tag_t req_tag, rsp_tag;
  logic [5:0] due;
  logic [5:0][63:0] golden;
  dot_tag_t [5:0] tags;
  int sent, received;
  always #5 clk = ~clk;
  openbpu4_k32 dut (.*);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      due <= '0;
      received <= 0;
    end else begin
      assert (req_ready && block_short_o == due[0] && empty_o == !(|due));
      assert (rsp_valid == due[5]);
      if (rsp_valid) begin
        if (rsp_tag !== tags[5] || d !== golden[5])
          $fatal(1, "K32 beat %0d tag %h data %h expected %h", received, rsp_tag, d, golden[5]);
        received <= received + 1;
      end
      due <= {due[4:0],req_valid};
      golden <= {golden[4:0],expected};
      tags <= {tags[4:0], req_tag};
    end
  end
  initial begin
    int fd, n;
    string vectors;
    if (!$value$plusargs("vectors=%s", vectors)) $fatal(1, "Missing input file");
    fd = $fopen(vectors, "r");
    if (fd == 0) $fatal(1, "Cannot open input file");
    req_valid = 0;
    sent = 0;
    repeat (3) @(negedge clk);
    rst_n = 1;
    // Reset with an outstanding beat. It must never reach a new launch.
    req_valid = 1;
    @(negedge clk);
    rst_n = 0;
    req_valid = 0;
    @(negedge clk);
    rst_n = 1;
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%h %h %h %h", a, b, c, expected);
      if (n != 4) begin
        if (!$feof(fd)) $fatal(1, "Malformed vector");
        break;
      end
      req_valid = 1;
      req_tag = dot_tag_t'(sent);
      sent++;
      @(negedge clk);
      req_valid = 0;
      if (sent % 23 == 1) repeat (2) @(negedge clk);
    end
    $fclose(fd);
    repeat (7) @(negedge clk);
    if (!empty_o || received != sent || sent != 36945) $fatal(1, "Drain %0d/%0d",received,sent);
    $display("K32 PASS %0d accepted pairs, all byte pairs, C classes, feedback and drain",sent);
    $finish;
  end
endmodule
