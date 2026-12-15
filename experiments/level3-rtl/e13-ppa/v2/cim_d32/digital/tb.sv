module tb;
  logic clk, wr, rd;
  logic [6:0] addr;
  logic [127:0] data, key;
  logic [7:0] qs, ks;
  logic [9:0] exp_want;
  logic fault_want;
  logic [26:0] want;
  logic [127:0] rows [0:127];
  logic [127:0] resident, masked;
  logic [223:0] pp;
  wire [26:0] actual [0:8];
  wire [26:0] reference_result;
  wire [63:0] controls [0:8];

  openbpu4_fold_score_slice reference (
    .clk, .read_i(rd), .write_i(wr), .addr_i(addr), .data_i(data), .key_i(key),
    .active_o(reference_result[26]), .partial_o(reference_result[25:0])
  );

  for (genvar m = 0; m < 9; m++) begin : test
    localparam bit IS_PP = m == 4 || m == 5;
    localparam int C = IS_PP ? 64 : m >= 6 ? 32 : 1;
    wire [C-1:0] steer;
    wire [(IS_PP ? 224 : 128)-1:0] response;
    if (IS_PP) assign response = pp;
    else if (m >= 6) assign response = masked;
    else assign response = resident;
    assign controls[m] = 64'(steer);
    d32 #(.MODE(m)) dut (
      .clk, .read_i(rd), .key_i(key), .response_i(response),
      .steer_o(steer), .active_o(actual[m][26]), .partial_o(actual[m][25:0])
    );
  end

  wire [127:0] masked_d;
  wire [223:0] pp_d;
  for (genvar i = 0; i < 32; i++) begin : memory
    wire [3:0] q = rows[addr][4*i+:4];
    wire [3:0] k = key[4*i+:4];
    wire [1:0] a = {|q[2:1],q[0]};
    wire [1:0] b = controls[4][2*i+:2];
    // Poison disabled lanes. Disabled PP rails inside an enabled lane must
    // resolve to zero. Other logic remains driven from the real code bits.
    assign masked_d[4*i+:4] = controls[6][i] ? q : 4'bxxxx;
    assign pp_d[7*i+:7] = (|k[2:0]) ? {q[3:1],a[1]&b[1],a[1]&b[0],a[0]&b[1],a[0]&b[0]} : 7'bxxxxxxx;
  end

  logic [3:0] owner;
  logic [26:0] expect_q [0:3];
  logic [9:0] exp_expect [0:3];
  logic [9:0] exponent [1:3];
  logic [7:0] qs_q, ks_q;
  always_ff @(posedge clk) begin
    owner <= {owner[2:0],rd};
    expect_q[0] <= want;
    exp_expect[0] <= exp_want;
    for (int t = 1; t <= 3; t++) begin
      expect_q[t] <= expect_q[t-1];
      exp_expect[t] <= exp_expect[t-1];
    end
    // Unchanged Folded owner timing and scale expression. No local scale gating.
    exponent[1] <= {2'd0,qs_q} + {2'd0,ks_q} - 10'd254;
    exponent[2] <= exponent[1];
    exponent[3] <= exponent[2];
    if (wr) rows[addr] <= data;
    if (rd) begin
      qs_q <= qs;
      ks_q <= ks;
      resident <= rows[addr];
      masked <= masked_d;
      pp <= pp_d;
    end
  end

  integer trace, rc, edges, issued, observed;
  logic bad;
  logic [31:0] masks;
  logic [63:0] steering;
  initial begin
    clk = 0;
    trace = $fopen("vectors.hex","r");
    if (trace == 0) $fatal(1,"Missing file");
    edges = 0;
    issued = 0;
    observed = 0;
    while (!$feof(trace)) begin
      rc = $fscanf(trace,"%h %h %h %h %h %h %h %h %h %h\n",
                   wr,rd,addr,data,key,qs,ks,want,exp_want,fault_want);
      if (rc != 10 || (wr && rd)) $fatal(1,"Bad edge %d",edges);
      if (rd) issued++;
      for (int i = 0; i < 32; i++) begin
        masks[i] = rd && |key[4*i+:3];
        steering[2*i+:2] = rd ? {|key[4*i+1+:2], key[4*i]} : 2'b00;
      end
      #1;
      for (int m = 0; m < 9; m++) begin
        if (controls[m] !== (m >= 6 ? {32'd0,masks} : m >= 4 ? steering : 64'(rd)))
          $fatal(1,"Steering %d mode %d",edges,m);
      end
      clk = 1;
      #1;
      bad = owner[0] && ((&qs_q) || (&ks_q));
      if (bad !== fault_want) $fatal(1,"Scale fault owner at %d",edges);
      if (edges >= 3 && owner[3]) begin
        observed++;
        if (exponent[3] !== exp_expect[3] || reference_result !== expect_q[3])
          $fatal(1,"Oracle %d expected %h got %h",edges,expect_q[3],reference_result);
        for (int m = 0; m < 9; m++)
          if (actual[m] !== reference_result)
            $fatal(1,"Edge %d mode %d expected %h got %h",edges,m,reference_result,actual[m]);
      end
      clk = 0;
      edges++;
    end
    if (issued != observed || observed == 0) $fatal(1,"Drain mismatch");
    $display("PASS 9 modes edges=%0d accepted=%0d observed=%0d",edges,issued,observed);
    $finish;
  end
endmodule
