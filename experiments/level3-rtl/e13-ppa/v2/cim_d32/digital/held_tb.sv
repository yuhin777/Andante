// Drive the original step counter and key-response selector against a synchronous
// key store. Match the captured and held alternatives on every owned D32 result.
module held_tb;
  logic clk, rst_n, start, clear, h64, wr;
  logic [1:0] slice;
  logic [1:0][19:0] bounds;
  logic [127:0] data;
  logic [6:0] addr;
  logic [511:0] lines [0:16];
  logic [511:0] key_data;
  logic [127:0] words [0:127];
  wire [4:0] line_idx;
  wire key_rd, release_key, issue, rd;
  controller c (
    .clk, .rst_n, .start_i(start), .clear_i(clear), .h64_i(h64), .bounds_i(bounds),
    .group_i(15'd0), .key_data_i(key_data), .key_rd_o(key_rd), .key_line_o(line_idx),
    .release_o(release_key), .issue_o(issue), .live_o(rd)
  );
  wire load = rst_n && !clear && !start && c.running_q &&
              c.step_q == (slice[1] ? 8'd2 : 8'd1);
  wire [127:0] next_key = key_data[128*{c.key_q[0],slice[0]}+:128];
  wire [127:0] parent = c.key_bits_q[128*slice+:128];
  wire [6:0] query_addr = rd ? c.issue_addr : addr;
  wire [26:0] expected;
  openbpu4_fold_score_slice ref_slice (
    .clk, .read_i(rd), .write_i(wr), .addr_i(query_addr), .data_i(data),
    .key_i(parent), .active_o(expected[26]), .partial_o(expected[25:0])
  );

  wire [26:0] actual [0:19];
  wire [63:0] steer [0:19];
  logic [127:0] resident, masked;
  logic [223:0] pp;
  wire [223:0] packed_pp;
  wire [127:0] packed_mask;
  for (genvar i=0; i<32; i++) begin : response
    wire [3:0] q = words[query_addr][4*i+:4];
    wire [1:0] a = {|q[2:1],q[0]};
    wire [1:0] b = steer[13][2*i+:2];
    assign packed_pp[7*i+:7] = (|b) ? {q[3:1],a[1]&b[1],a[1]&b[0],a[0]&b[1],a[0]&b[0]} : 7'bxxxxxxx;
    assign packed_mask[4*i+:4] = steer[15][i] ? q : 4'bxxxx;
  end
  for (genvar m=0; m<20; m++) begin : check
    localparam int S = m==18 ? 2 : m==19 ? 7 : m>=9 ? m-9 : m;
    localparam bit PP = S==4 || S==5;
    localparam int WIDTH = PP ? 64 : S>=6 ? 32 : 1;
    wire [WIDTH-1:0] control;
    wire [(PP ? 224 : 128)-1:0] q;
    if (PP) assign q = pp;
    else if (S>=6) assign q = masked;
    else assign q = resident;
    assign steer[m] = 64'(control);
    d32 #(.MODE(m)) dut (
      .clk, .read_i(rd), .load_key_i(load), .key_i(next_key), .response_i(q),
      .steer_o(control), .active_o(actual[m][26]), .partial_o(actual[m][25:0])
    );
  end

  logic [3:0] owned;
  logic [127:0] previous_key;
  logic previous_last;
  always_ff @(posedge clk) begin
    if (!rst_n || clear) begin
      owned <= '0;
      previous_last <= 1'b0;
    end else begin
      owned <= {owned[2:0],rd};
      previous_last <= c.last_issue;
    end
    if (key_rd) key_data <= lines[line_idx];
    if (wr) words[addr] <= data;
    if (rd) begin
      previous_key <= parent;
      resident <= words[query_addr];
      pp <= packed_pp;
      masked <= packed_mask;
    end
  end

  integer n_issued, n_valid, n_observed, n_load, n_last, cycles;
  task automatic tick;
    #1;
    if (rst_n && !clear) begin
      if (owned[0] && parent !== previous_key) $fatal(1,"K changed before product");
      if (load && (rd || owned[0] || previous_last)) $fatal(1,"Early K reuse");
      if (load) n_load++;
      if (issue) n_issued++;
      if (c.last_issue) n_last++;
      if (rd) begin
        n_valid++;
        if (check[10].dut.parent_q !== parent) $fatal(1,"K load lane");
        if (steer[4] !== steer[13] || steer[6] !== steer[15]) $fatal(1,"K steering");
      end
    end
    clk = 1;
    #1;
    if (owned[3]) begin
      n_observed++;
      if ((^expected) === 1'bx) $fatal(1,"Uninitialized reference");
      for (int i=0; i<20; i++)
        if (actual[i] !== expected)
          $fatal(1,"Edge %0d mode %0d expected %h got %h",cycles,i,expected,actual[i]);
    end
    clk = 0;
    cycles++;
  endtask

  initial begin
    n_issued=0;
    n_load=0;
    n_valid=0;
    n_observed=0;
    n_last=0;
    cycles=0;
    clk=0;
    clear=0;
    rst_n=0;
    start=0;
    wr=0;
    h64=0;
    bounds='0;
    slice=0;
    addr=0;
    data=0;
    tick();
    rst_n=1;
    wr=1;
    for (int i=0; i<128; i++) begin
      addr=7'(i);
      data={$urandom,$urandom,$urandom,$urandom};
      tick();
    end
    wr=0;
    for (int i=0; i<4; i++) begin
      for (int row=0; row<17; row++)
        for (int word=0; word<16; word++) lines[row][32*word+:32]=$urandom;
      slice=2'(i);
      h64=!i[0];
      bounds=i[0] ? {20'd13,20'd11} : {20'd16,20'd16};
      start=1;
      tick();
      start=0;
      while (!release_key) begin
        if (cycles>9000) $fatal(1,"Timeout");
        tick();
      end
      tick();
      repeat (64) tick();
    end
    if (n_load!=64 || n_last!=64 || n_issued!=6144 || n_valid!=5632 || n_observed!=n_valid)
      $fatal(1,"Count mismatch %0d %0d %0d %0d",n_load,n_last,n_issued,n_valid);
    $display("PASS held modes=20 loads=%0d last=%0d slots=%0d live=%0d observed=%0d",
             n_load,n_last,n_issued,n_valid,n_observed);
    $finish;
  end
endmodule
