// Mirror the frozen stimulus packing. No values from the old RTL generate
// expectations. Both implementations must match the same ordered oracle.
module tb_pair;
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
  wire [OBS-1:0] seen [0:1];
  for (genvar i = 0; i < 2; i++) begin : arm
    wire key_rd_o, issue_o, live_o, release_o, done_o, rank_valid_o, rank_row_o;
    wire fault_o, fault_row_o;
    wire [4:0] key_line_o;
    wire [18:0] rank_id_o, fault_id_o;
    wire [31:0] rank_o;
    wire [5:0] fault_head_o;
    if (i == 0) begin : selected
      frozen_fold_score dut (.*);
    end else begin : selected
      openbpu4_fold_score dut (.*);
    end
    assign seen[i] = {key_rd_o,key_line_o,issue_o,live_o,release_o,done_o,
      rank_valid_o,rank_row_o,rank_id_o,rank_o,fault_o,fault_row_o,fault_id_o,fault_head_o,
      selected.dut.owner_q[3].live,selected.dut.partial,selected.dut.active,
      selected.dut.owner_q[11].live,selected.dut.low_dot,
      selected.dut.owner_q[19].live,selected.dut.high_dot};
  end

  // C12 takes a private copy of K at each live issue. Compare the
  // retained value on the next edge, when both consumers use it.
  for (genvar s = 0; s < 4; s++) begin : key_check
    wire [127:0] old_k = arm[0].selected.dut.g_slice[s].slice.key_q;
    wire [127:0] new_k = arm[1].selected.dut.g_slice[s].slice.key_q;
    wire load = arm[1].selected.dut.g_slice[s].slice.load_key_i;
    wire read_q = arm[1].selected.dut.g_slice[s].slice.read_i;
    wire write_q = arm[1].selected.dut.g_slice[s].slice.write_i;
    always_ff @(posedge clk) if (rst_n && !clear_i) begin
      assert (!(read_q && (load || write_q)));
      if (arm[1].selected.dut.owner_q[0].live)
        assert (old_k == new_k && !load);
    end
  end

  logic [OBS-1:0] expected, mask;
  integer f, rc, cycles;
  initial begin
    f = $fopen("score.hex","r");
    if (f == 0) $fatal(1,"Missing scorer vectors");
    cycles = 0;
    clk = 0;
    while (!$feof(f)) begin
      rc = $fscanf(f,"%h %h %h",drive,expected,mask);
      if (rc == 3) begin
        #1;
        for (int j = 0; j < 2; j++)
          if ((seen[j] & mask) !== expected)
            $fatal(1,"Scorer cycle %0d arm %0d difference %h",cycles,j,(seen[j]&mask)^expected);
        clk = 1;
        #1;
        clk = 0;
        cycles++;
      end else if (!$feof(f)) $fatal(1,"Bad scorer vector");
    end
    $fclose(f);
    $display("PASS paired score cycles=%0d",cycles);
    $finish;
  end
endmodule
