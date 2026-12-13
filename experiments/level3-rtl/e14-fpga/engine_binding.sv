// The port transcript must match before and after Vivado memory inference.
// H32, Top-512, opposite signs, an all-tied cutoff and a nonterminal merge.
`timescale 1ns/1ps
module engine_binding;
  logic clk = 0, rst_n = 0, clear_i = 0, start_i = 0;
  logic [511:0] desc_i;
  logic busy_o, rd_valid_o, rd_ready_i, rsp_valid_i, rsp_ready_o;
  logic [60:0] rd_o;
  logic [515:0] rsp_i;
  logic wr_valid_o, wr_ready_i, wr_retire_i;
  logic [63:0] wr_addr_o;
  logic [511:0] wr_data_o;
  logic fault_o, fault_row_o;
  logic [18:0] fault_id_o;
  logic [5:0] fault_head_o;
  openbpu4_fold_engine dut (.*);

  localparam logic [63:0] Q = 64'h100001000;
  localparam logic [63:0] K = 64'h100020000;
  localparam logic [63:0] OUT = 64'h100100000;
  localparam int QueryLines = 72, Lines = QueryLines + 65*17;

  // E2M1 +1 and -1, UE8M0 scale 1 and unit FP32 weights. Even keys
  // match the first row. Odd keys match the second row.
  function automatic logic [511:0] data_line(input int idx);
    int line;
    if (idx < QueryLines) begin
      line = idx % 18;
      if (line == 16) return {64{8'h7f}};
      if (line == 17) return {16{32'h3f800000}};
      return idx < 36 ? {128{4'h2}} : {128{4'ha}};
    end
    if ((idx-QueryLines)%17 == 16) return {64{8'h7f}};
    return {{64{4'ha}}, {64{4'h2}}};
  endfunction

  initial begin
    int fd, reads, writes, reply, retired, due[64], last, reordered, overlap;
    logic [63:0] expect_addr;
    logic [31:0] id;
    logic [511:0] data;
    fd = $fopen("engine.trace", "w");
    if (fd == 0) $fatal(1, "Cannot write trace");
    reads = 0;
    writes = 0;
    reply = -1;
    retired = 0;
    last = -1;
    reordered = 0;
    overlap = 0;
    data = '0;
    desc_i = {192'd0,32'd1025,32'd1025,32'd8,32'd65,OUT,K,Q};
    // Keep reset asserted beyond the Xilinx global simulation reset.
    for (int t = 0; t < 120000; ++t) begin
      rst_n = t >= 10;
      // Abort with the first Q reply in flight. L2 drains that response
      // without delivering it to the cleared engine. Reuse the descriptor.
      start_i = t == 12 || t == 20;
      clear_i = t == 15;
      if (clear_i) begin
        if (reads != 1 || reply != 16) $fatal(1, "Expected a pending Q read");
        reply = -1;
        reads = 0;
      end
      rd_ready_i = t%7 != 1;
      rsp_valid_i = t == reply;
      rsp_i = {3'd0, data, 1'b0};
      wr_ready_i = t%4 != 1 && t%11 != 0;
      // The engine sees one pulse per retirement. L2 owns the response IDs.
      wr_retire_i = 0;
      for (int j = 0; j < writes; j++) begin
        if (!wr_retire_i && due[j] >= 0 && due[j] <= t) begin
          wr_retire_i = 1;
          due[j] = -1;
          if (j < last) reordered++;
          last = j;
          retired++;
        end
      end
      #9;
      if (t >= 13) begin
        if (fault_o !== 0 || rsp_ready_o !== 1 || $isunknown({busy_o,rd_valid_o,wr_valid_o}))
          $fatal(1, "Invalid control at %0d", t);
        $fdisplay(fd, "%0d %b%b%b", t, busy_o, rd_valid_o, wr_valid_o);
        if (t >= 16 && t <= 20 && (busy_o || rd_valid_o || wr_valid_o))
          $fatal(1, "Stale activity after clear");
        if (rd_valid_o) begin
          expect_addr = reads < QueryLines ? Q+64*64'(reads) : K+64*(64'(reads)-64'(QueryLines));
          if (rd_o !== {expect_addr[63:6], 3'd0} || reply >= t || reads >= Lines)
            $fatal(1, "Read address or issue at %0d", t);
          if (rd_ready_i) begin
            data = data_line(reads);
            reply = t + 3 + reads%11;
            reads++;
          end
        end
        if (wr_valid_o) begin
          if (reads != Lines || writes >= 64 || wr_addr_o !== OUT+64*64'(writes))
            $fatal(1, "Write address at %0d", t);
          for (int j = 0; j < 16; j++) begin
            id = 2*((writes%32)*16+j)+(writes < 32 ? 2 : 1);
            if (wr_data_o[32*j+:32] !== id) $fatal(1, "Winner at line %0d word %0d", writes,j);
          end
          if (wr_ready_i) begin
            if (writes-retired >= 16) $fatal(1, "Response queue overflow");
            if (wr_retire_i) overlap++;
            due[writes] = t + (writes%2 == 0 ? 48 : 16);
            writes++;
          end
        end
        if (t > 20 && !busy_o) begin
          if (reads != Lines || writes != 64 || retired != 64 || wr_retire_i)
            $fatal(1, "Premature completion");
          if (reordered == 0 || overlap == 0) $fatal(1, "Missing retirement coverage");
          $fclose(fd);
          $display("PASS engine binding reads=%0d writes=%0d tick=%0d reorder=%0d overlap=%0d",
                   reads,writes,t,reordered,overlap);
          $finish;
        end
      end
      #1 clk = 1;
      #10 clk = 0;
    end
    $fatal(1, "Binding timeout");
  end
endmodule
