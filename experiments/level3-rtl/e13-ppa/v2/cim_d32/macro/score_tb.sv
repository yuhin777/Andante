// Observe pre-edge ownership, arithmetic, fault and rank on the same
// stimulus in the frozen scorer and ten verification-only integrations.
module score_tb;
  logic clk;
  logic [710:0] drive;
  wire rst_n, clear_i, q_wr_i, scale_wr_i, weight_wr_i, start_i, h64_i;
  wire [6:0] q_addr_i;
  wire [1:0] q_slice_i;
  wire [127:0] q_data_i;
  wire [14:0] group_i;
  wire [1:0][19:0] bounds_i;
  wire [511:0] key_data_i;
  assign {rst_n,clear_i,q_wr_i,scale_wr_i,weight_wr_i,start_i,h64_i,
          q_addr_i,q_slice_i,q_data_i,group_i,bounds_i,key_data_i} = drive;

  localparam int OBS = 1+5+1+1+1+1+1+1+19+32+1+1+19+6+1+104+4+1+32+1+32;
  localparam int ARMS = 11;
  wire [OBS-1:0] seen [0:ARMS-1];
  for (genvar i=0; i<ARMS; i++) begin : check
    wire key_rd_o, release_o, rank_valid_o, rank_row_o, done_o;
    wire fault_o, fault_row_o, issue_o, live_o;
    wire [4:0] key_line_o;
    wire [18:0] rank_id_o, fault_id_o;
    wire [31:0] rank_o;
    wire [5:0] fault_head_o;
    wire [103:0] partial;
    wire [3:0] active;
    wire partial_valid, low_valid, high_valid;
    wire [31:0] low_dot, high_dot;
    if (i==0) begin : original
      openbpu4_fold_score s (.*);
      assign partial_valid = s.owner_q[3].live;
      assign low_valid = s.owner_q[11].live;
      assign high_valid = s.owner_q[19].live;
      assign partial = s.partial;
      assign active = s.active;
      assign low_dot = s.low_dot;
      assign high_dot = s.high_dot;
    end else begin : modified
      // 1..3 direct, 4..6 quad, 7 term mono, 8..9 mirrored term, 10 held C12.
      localparam int MODE = i<=3 ? 27 : i<=6 ? 26 : i<=9 ? 15 : 9;
      localparam int TOPOLOGY = i<=3 ? i-1 : i<=6 ? i-4 : (i==8 || i==9) ? 2 : 0;
      trial #(.MODE(MODE), .TOPOLOGY(TOPOLOGY), .HOLD_ZERO(i==9)) s (.*);
      assign partial_valid = s.owner_q[3].live;
      assign low_valid = s.owner_q[11].live;
      assign high_valid = s.owner_q[19].live;
      assign partial = s.partial;
      assign active = s.active;
      assign low_dot = s.low_dot;
      assign high_dot = s.high_dot;
    end
    assign seen[i] = {key_rd_o,key_line_o,issue_o,live_o,release_o,done_o,
      rank_valid_o,rank_row_o,rank_id_o,rank_o,fault_o,fault_row_o,fault_id_o,
      fault_head_o,partial_valid,partial,active,low_valid,low_dot,high_valid,high_dot};
  end

  logic [OBS-1:0] expect_data, mask;
  integer f, n, rc;
  initial begin
    clk=0;
    n=0;
    f=$fopen("score.hex","r");
    if (f==0) $fatal(1,"Missing input");
    while (!$feof(f)) begin
      rc=$fscanf(f,"%h %h %h",drive,expect_data,mask);
      if (rc==3) begin
        #1;
        for (int j=0; j<ARMS; j++)
          if ((seen[j] & mask) !== expect_data)
            $fatal(1,"Mismatch t=%0d arm=%0d actual=%h expected=%h diff=%h",
                   n,j,seen[j]&mask,expect_data,(seen[j]&mask)^expect_data);
        clk=1;
        #1;
        clk=0;
        n++;
      end else if (!$feof(f)) $fatal(1,"Malformed input");
    end
    $fclose(f);
    $display("PASS scorer arms=%0d cycles=%0d",ARMS,n);
    $finish;
  end
endmodule
