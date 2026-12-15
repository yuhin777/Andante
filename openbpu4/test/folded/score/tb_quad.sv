// Full-range arithmetic on the production D32 slice. This adapter supplies
// synthetic ownership for the stand-alone macro vectors. The engine bench
// separately checks the real programming beat on a synchronous abort.
module tb_quad;
  logic clk, clear, wr, rd, load_k, owned;
  logic [6:0] addr;
  logic [127:0] data, key, row;
  logic [26:0] expected;
  wire [26:0] result;
  openbpu4_fold_score_slice dut (
    .clk, .write_i(wr && !clear), .read_i(rd && !clear), .load_key_i(load_k && !clear),
    .addr_i(addr), .data_i(data), .key_i(key),
    .active_o(result[26]), .partial_o(result[25:0])
  );

  integer f, rc, cycles, live;
  initial begin
    f = $fopen("slice.hex","r");
    if (!f) $fatal(1,"Missing slice vectors");
    cycles = 0;
    live = 0;
    clk = 0;
    while (!$feof(f)) begin
      rc = $fscanf(f,"%h %h %h %h %h %h %h %h %h %h",clear,wr,rd,addr,data,load_k,key,row,owned,expected);
      if (rc == 10) begin
        if (!load_k) key = 'x;
        if (!wr) data = 'x;
        #1;
        clk = 1;
        #1;
        if (!clear && rd && dut.resident_q !== row)
          $fatal(1,"Wrong Q row at cycle %0d",cycles);
        if (owned) begin
          if (result !== expected)
            $fatal(1,"D32 at cycle %0d got %h expected %h",cycles,result,expected);
          live++;
        end
        clk = 0;
        cycles++;
      end else if (!$feof(f)) $fatal(1,"Bad slice vector");
    end
    $fclose(f);
    $display("PASS quad cycles=%0d live=%0d",cycles,live);
    $finish;
  end
endmodule
