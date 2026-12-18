// Mirror the frozen stimulus packing. No values from the old RTL generate
// expectations. Both implementations must match the same ordered oracle.
module tb_pair;
  logic clk;
  logic [710:0] drive, shared_drive;
  wire rst_n, clear_i, q_wr_i, scale_wr_i, weight_wr_i, start_i, h64_i;
  wire [6:0] q_addr_i;
  wire [1:0] q_slice_i;
  wire [127:0] q_data_i;
  wire [14:0] group_i;
  wire [1:0][19:0] bounds_i;
  assign {rst_n,clear_i,q_wr_i,scale_wr_i,weight_wr_i,start_i,h64_i,
          q_addr_i,q_slice_i,q_data_i,group_i,bounds_i} = drive[710:512];

  localparam int OBS = 1+5+1+1+1+1+1+1+19+32+1+1+19+6+1+104+4+1+32+1+32;
  wire [OBS-1:0] seen [0:1];
  wire [3:0][127:0] frozen_key;
  for (genvar i = 0; i < 2; i++) begin : arm
    localparam int PARTIAL = i == 0 ? 3 : 7;
    wire [511:0] key_data_i = i == 0 ? drive[511:0] : shared_drive[511:0];
    wire key_rd_o, issue_o, live_o, release_o, done_o, rank_valid_o, rank_row_o;
    wire fault_o, fault_row_o;
    wire [4:0] key_line_o;
    wire [18:0] rank_id_o, fault_id_o;
    wire [31:0] rank_o;
    wire [5:0] fault_head_o;
    if (i == 0) begin : selected
      frozen_fold_score dut (.*);
      for (genvar s = 0; s < 4; s++)
        assign frozen_key[s] = dut.g_slice[s].slice.key_q;
    end else begin : selected
      openbpu4_fold_score dut (
        .native_i(1'b0), .native_beat_i('0), .scan_i(1'b1), .native_data_o(), .*
      );
      // C12 takes a private copy of K at each live issue. Delay the high copy
      // to compare it on the actual high product edge, even across key changes.
      for (genvar s = 0; s < 4; s++) begin : key_check
        localparam int CAPTURE = s < 2 ? 0 : 5;
        logic [4:0][127:0] delay_q;
        always_ff @(posedge clk) delay_q <= {delay_q[3:0],frozen_key[s]};
        wire [127:0] ref_k = s < 2 ? frozen_key[s] : delay_q[4];
        `define SLICE dut.g_lane[s/2].unit.g_slice[s%2].slice
        wire [127:0] new_k = `SLICE.key_q;
        wire load = `SLICE.load_key_i;
        wire read_q = `SLICE.read_i;
        wire write_q = `SLICE.write_i;
        `undef SLICE
        always_ff @(posedge clk) if (rst_n && !clear_i) begin
          assert (!(read_q && (load || write_q)));
          if (dut.owner_q[CAPTURE].live)
            assert (ref_k == new_k && !load);
        end
      end
    end
    assign seen[i] = {key_rd_o,key_line_o,issue_o,live_o,release_o,done_o,
      rank_valid_o,rank_row_o,rank_id_o,rank_o,fault_o,fault_row_o,fault_id_o,fault_head_o,
      selected.dut.owner_q[PARTIAL].live,selected.dut.partial,selected.dut.active,
      selected.dut.owner_q[11].live,selected.dut.low_dot,
      selected.dut.owner_q[19].live,selected.dut.high_dot};
  end

  logic [OBS-1:0] expected [0:1], mask [0:1];
  integer f, candidate, rc, shared_rc, cycles;
  initial begin
    f = $fopen("score.hex","r");
    candidate = $fopen("shared.hex","r");
    if (f == 0 || candidate == 0) $fatal(1,"Missing scorer vectors");
    cycles = 0;
    clk = 0;
    while (!$feof(f)) begin
      rc = $fscanf(f,"%h %h %h",drive,expected[0],mask[0]);
      shared_rc = $fscanf(candidate,"%h %h %h",shared_drive,expected[1],mask[1]);
      if (rc != shared_rc) $fatal(1,"Mismatched trace lengths");
      if (rc == 3) begin
        if (drive[710:512] !== shared_drive[710:512])
          $fatal(1,"Mismatched scorer control at cycle %0d",cycles);
        #1;
        for (int j = 0; j < 2; j++)
          if ((seen[j] & mask[j]) !== expected[j])
            $fatal(1,"Scorer cycle %0d arm %0d difference %h",cycles,j,(seen[j]&mask[j])^expected[j]);
        clk = 1;
        #1;
        clk = 0;
        cycles++;
      end else if (!$feof(f)) $fatal(1,"Bad scorer vector");
    end
    $fclose(f);
    $fclose(candidate);
    $display("PASS paired score cycles=%0d",cycles);
    $finish;
  end
endmodule
