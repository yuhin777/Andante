// Full-range arithmetic on the production D32 slice. This adapter supplies
// synthetic ownership for the stand-alone macro vectors. The engine bench
// separately checks the real programming beat on a synchronous abort.
module tb_quad;
  logic clk, clear, wr, rd, load_k, owned;
  logic [6:0] addr;
  logic [127:0] data, key, row;
  logic [26:0] expected;
  logic [26:0] result;
  logic read_q, active_q;
  // Alternate the loaded half, leaving its neighbor unknown. A simultaneous
  // capture still uses the old key and the old selection on the load edge.
  logic select_q = 1'b0;
  always_ff @(posedge clk) if (load_k && !clear) select_q <= !select_q;
  wire active;
  wire [1:0][12:0] sign_mag;
  openbpu4_cim_d32 dut (
    .scan_i(1'b1), .fire_i(read_q && !clear), .a_i(128'd0), .b_i(128'd0),
    .clk, .write_i(wr && !clear), .read_i(rd && !clear), .load_key_i(load_k && !clear),
    .addr_i(addr), .data_i(data), .key_sel_i(select_q),
    .key_i(select_q ? key : 128'bx), .key_odd_i(select_q ? 128'bx : key),
    .active_o(active), .sign_mag_o(sign_mag)
  );

  // Keep the frozen observation edge. S0 receives the held Q word one
  // edge after the read. S1 emits sign and magnitude one edge later.
  function automatic logic [12:0] signed_sum(input logic [12:0] x);
    return x[12] ? -{1'b0,x[11:0]} : {1'b0,x[11:0]};
  endfunction
  always_ff @(posedge clk) begin
    read_q <= rd && !clear;
    active_q <= active;
    result <= {active_q,signed_sum(sign_mag[1]),signed_sum(sign_mag[0])};
  end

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
