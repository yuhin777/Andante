// Both implementations use the same logical operands and arithmetic oracle.
// Each trace has its own key line requests, dot order and rank slots.
module tb_pair;
  logic clk;
  logic [710:0] drive, shared_drive;
  localparam int OBS = 1+5+1+1+1+1+1+1+19+32+1+1+19+6+1+104+4+1+32+1+32;
  wire [OBS-1:0] seen [0:1];
  logic [511:0] expected_key;
  logic [5:0][511:0] key_delay;
  always_ff @(posedge clk) key_delay <= {key_delay[4:0],expected_key};
  for (genvar i = 0; i < 2; i++) begin : arm
    localparam int PARTIAL = i == 0 ? 3 : 7;
    wire [710:0] inputs = i == 0 ? drive : shared_drive;
    wire rst_n, clear_i, q_wr_i, scale_wr_i, weight_wr_i, start_i, h64_i;
    wire [6:0] q_addr_i;
    wire [1:0] q_slice_i;
    wire [127:0] q_data_i;
    wire [14:0] group_i;
    wire [1:0][19:0] bounds_i;
    assign {rst_n,clear_i,q_wr_i,scale_wr_i,weight_wr_i,start_i,h64_i,
            q_addr_i,q_slice_i,q_data_i,group_i,bounds_i} = inputs[710:512];
    wire [511:0] key_data_i = inputs[511:0];
    wire key_rd_o, issue_o, live_o, release_o, done_o, rank_valid_o, rank_row_o;
    wire fault_o, fault_row_o;
    wire [4:0] key_line_o;
    wire [18:0] rank_id_o, fault_id_o;
    wire [31:0] rank_o;
    wire [5:0] fault_head_o;
    if (i == 0) begin : selected
      frozen_fold_score dut (.*);
    end else begin : selected
      openbpu4_fold_score dut (
        .native_i(1'b0), .native_beat_i('0), .scan_i(1'b1), .native_data_o(), .chain_o(), .*
      );
      // Compare both halves to the issue's full key from the Python oracle.
      // The delayed high half must still match after the next phase starts.
      for (genvar s = 0; s < 4; s++) begin : key_check
        localparam int CAPTURE = s < 2 ? 0 : 5;
        wire [127:0] ref_k = key_delay[CAPTURE][128*s+:128];
        `define SLICE dut.g_lane[s/2].unit.g_slice[s%2].slice
        wire [127:0] new_k = `SLICE.rhs;
        wire read_q = `SLICE.read_i;
        wire write_q = `SLICE.write_i;
        `undef SLICE
        always_ff @(posedge clk) if (rst_n && !clear_i) begin
          // A key load can coincide with a Q read and the last
          // consumption of the old K. Q and K are distinct arrays.
          assert (!(read_q && write_q));
          if (dut.owner_q[CAPTURE].live)
            assert (ref_k == new_k);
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
  // Copy file data to the DUT drives explicitly before combinational settling.
  logic [710:0] in_ref, in_pair;
  logic [511:0] in_key;
  initial begin
    f = $fopen("score.hex","r");
    candidate = $fopen("shared.hex","r");
    if (f == 0 || candidate == 0) $fatal(1,"Missing scorer vectors");
    cycles = 0;
    clk = 0;
    while (!$feof(f)) begin
      rc = $fscanf(f,"%h %h %h",in_ref,expected[0],mask[0]);
      shared_rc = $fscanf(candidate,"%h %h %h %h",in_pair,expected[1],mask[1],in_key);
      if (rc == 3) begin
        if (shared_rc != 4) $fatal(1,"Missing paired-key observation at cycle %0d",cycles);
        drive = in_ref;
        shared_drive = in_pair;
        expected_key = in_key;
        if (drive[705] !== shared_drive[705])
          $fatal(1,"Mismatched scorer launch at cycle %0d",cycles);
        #1;
        for (int j = 0; j < 2; j++)
          if ((seen[j] & mask[j]) !== expected[j])
            $fatal(1,"Scorer cycle %0d arm %0d difference %h start=%b read=%b",
              cycles,j,(seen[j]&mask[j])^expected[j],drive[705],seen[j][OBS-1]);
        clk = 1;
        #1;
        clk = 0;
        cycles++;
      end else if (!$feof(f) || !$feof(candidate) || shared_rc > 0)
        $fatal(1,"Bad scorer vector or mismatched trace lengths");
    end
    $fclose(f);
    $fclose(candidate);
    $display("PASS paired score cycles=%0d",cycles);
    $finish;
  end
endmodule
