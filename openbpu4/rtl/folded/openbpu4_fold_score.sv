// A group starts with the scale read. Hold group_i through the following
// low read and keep the tile shape stable through the last (possibly
// masked) rank slot. A streaming successor may start on chain_o.
// The original single-group interface holds group_i through done_o.
module openbpu4_fold_score #(
  parameter bit STREAMING = 1'b0,
  localparam int IdBits = STREAMING ? 20 : 19,
  localparam int GroupBits = IdBits - 4
) (
  input  logic clk, rst_n, clear_i,
  input  logic native_i, scan_i,
  input  openbpu4_pkg::cim_beat_t native_beat_i,
  output logic [1:0][31:0] native_data_o,
  input  logic q_wr_i,
  input  logic [6:0] q_addr_i,
  input  logic [1:0] q_slice_i,
  input  logic [127:0] q_data_i,
  input  logic scale_wr_i, weight_wr_i,
  input  logic start_i, h64_i,
  input  logic [GroupBits-1:0] group_i,
  input  logic [1:0][IdBits:0] bounds_i,
  input  logic [511:0] key_data_i,
  output logic key_rd_o,
  output logic [4:0] key_line_o,
  output logic release_o, rank_valid_o, rank_row_o,
  output logic [IdBits-1:0] rank_id_o,
  output logic [31:0] rank_o,
  output logic done_o, fault_o, fault_row_o,
  output logic [IdBits-1:0] fault_id_o,
  output logic [5:0] fault_head_o,
  output logic issue_o, live_o, chain_o
);
  typedef struct packed {
    logic valid, live, bank;
    logic [3:0] key;
    logic row;
    logic [5:0] head;
  } owner_t;

  // The final reduction can overlap the next group. A single parity bit
  // follows each owner. Neither context can be reused within the tail.
  logic [1:0][GroupBits-1:0] groups_q;
  logic bank_q;
  function automatic logic [GroupBits-1:0] group_of(input logic bank);
    return STREAMING ? groups_q[bank] : group_i;
  endfunction
  function automatic logic live(input logic bank, input logic [3:0] key, input logic row);
    return {1'b0,group_of(bank),key} < bounds_i[row];
  endfunction

  // V10 truncates finite K64 overflow toward zero, including the carry
  // into the second K64. Keep NaNs and the native result port unchanged.
  function automatic logic [31:0] scan_dot(input logic [31:0] fp);
    return STREAMING && fp[30:0] == 31'h7f80_0000 ? {fp[31],31'h7f7f_ffff} : fp;
  endfunction

  wire clear = !rst_n || clear_i;
  logic prime_q, running_q, tail_q;
  logic [1:0] rows_q;
  logic [6:0] slot;
  // A phase scores one row against a pair of adjacent keys. Keep the
  // pair through both rows. Reverse every other two-slot visit so the
  // key selection holds across head boundaries (0,1,1,0).
  logic [3:0] phase_q;
  logic [1:0][31:0] key_scale_q;
  wire [5:0] head = {slot[6:4],slot[2:1],~slot[3]};
  wire [6:0] issue_addr = {phase_q[0],head};
  wire [3:0] even_key = {phase_q[3:1],1'b0};
  wire [3:0] issue_key = {phase_q[3:1],slot[0] ^ slot[1]};
  // A prefix visits a pair iff its even key is live. Latch the row
  // mask on the low read, including when row 1 is the only consumer.
  // Keep both slots per head so masked odd tails retain the FMA phase.
  wire end_phase = issue_o && slot == (h64_i ? 7'd127 : 7'd63);
  wire scale_slot = slot == (h64_i ? 7'd126 : 7'd62);
  wire [2:0] incoming = prime_q ? 3'd0 : phase_q[3:1] + 3'd1;
  wire [IdBits:0] first_id = {1'b0,(prime_q ? group_i : group_of(bank_q)),incoming,1'b0};
  wire [1:0] incoming_rows = STREAMING ? {first_id < bounds_i[1],first_id < bounds_i[0]} : 2'b11;
  wire first_row = !phase_q[0] || !rows_q[0];
  wire last_row = phase_q[0] || !rows_q[1];
  wire last_pair = (&phase_q[3:1]) || !(|incoming_rows);
  wire last_phase = last_row && last_pair;
  wire end_group = end_phase && last_phase;
  // Read scales and low K in the last visited row. Capture low and
  // high on slots 0 and 5 of the first visited row of the next pair.
  wire next_pair = running_q && last_row && !last_pair;
  wire scale_rd = start_i || (next_pair && scale_slot);
  wire low_rd = prime_q || (next_pair && end_phase);
  wire pair_phase = running_q && first_row;
  wire high_rd = pair_phase && slot == 7'd4;
  wire capture_low = pair_phase && slot == 7'd0;
  wire capture_high = pair_phase && slot == 7'd5;
  assign key_rd_o = scale_rd || low_rd || high_rd;
  assign key_line_o = scale_rd ? 5'd16 : low_rd ? {2'b00,incoming} :
                      {2'b01,phase_q[3:1]};
  assign issue_o = running_q;
  assign live_o = issue_o && live(bank_q,issue_key,phase_q[0]);
  // The last high return no longer needs the slot after this edge.
  assign release_o = capture_high && last_pair;

  // At an odd tail, the even key may occupy the second slot. The
  // first edge still reads Q for it, even if the first dot is masked.
  wire meta_rd = issue_o && !slot[0] && live(bank_q,even_key,phase_q[0]);
  logic [4:0] high_rd_q;
  always_ff @(posedge clk) begin
    if (clear) begin
      prime_q <= 1'b0;
      running_q <= 1'b0;
      tail_q <= 1'b0;
      slot <= '0;
      phase_q <= '0;
    end else begin
      prime_q <= start_i;
      if (prime_q) begin
        bank_q <= group_i[0];
        groups_q[group_i[0]] <= group_i;
        running_q <= 1'b1;
      end else if (end_group) running_q <= 1'b0;
      if (low_rd) begin
        key_scale_q <= key_data_i[64*incoming+:64];
        rows_q <= incoming_rows;
        phase_q <= {incoming,!incoming_rows[0]};
      end else if (end_phase && !last_row) phase_q[0] <= 1'b1;
      if (running_q) slot <= end_phase ? 7'd0 : slot + 7'd1;
      // A phase lasts at least 64 clocks. Only its own two TOTALs
      // can retire in the 54 clocks after its last issue.
      if (end_group) tail_q <= 1'b1;
      else if (done_o) tail_q <= 1'b0;
    end
  end

  // Dot owner and weight advance at II=1. Only valid bits require a
  // reset. Metadata writes address one half of a single logical word.
  localparam int LO = 11, HI = 19, F = 8, MF = HI+F;
  owner_t [MF:0] owner_q;
  wire owner_t issue_owner = {issue_o,live_o,bank_q,issue_key,phase_q[0],head};
  logic [63:0] metadata [0:127];
  logic [63:0] meta_q;
  logic [31:0] ks_q;
  // Metadata arrives one edge after the first issue. Shift once per
  // pair on edges 1,3,...,19. Both consumers see the word at 20 and 21.
  localparam int WEIGHTS = (HI+1)/2;
  logic [WEIGHTS-1:0][31:0] weight_q;
  logic weight_tick_q;
  // If scale slot S is missed, the old TOTALs at S+46/+47 conflict
  // with new lane ADDs at start+38..45 for slips 1..9. Owner 7
  // clears at S+10. Use even slips to preserve the weight shift.
  wire late_slot = tail_q && !running_q && !prime_q && !owner_q[7].valid && !weight_tick_q;
  assign chain_o = STREAMING && ((running_q && last_phase && scale_slot) || late_slot);
  logic [4:0][15:0] high_qs_q;
  logic [1:0][15:0] high_ks_q;
  logic [3:0] bad_scale;
  always_ff @(posedge clk) begin
    if (clear) begin
      owner_q <= '0;
      high_rd_q <= '0;
    end else begin
      owner_q <= {owner_q[MF-1:0],issue_owner};
      high_rd_q <= {high_rd_q[3:0],meta_rd};
    end
    if (scale_wr_i) metadata[q_addr_i][31:0] <= q_data_i[31:0];
    else if (weight_wr_i) metadata[q_addr_i][63:32] <= q_data_i[31:0];
    else if (meta_rd) meta_q <= metadata[issue_addr];
    if (live_o) ks_q <= key_scale_q[issue_key[0]];
    high_qs_q <= {high_qs_q[3:0],meta_q[31:16]};
    // The old high K remains in use through slot 5 of the next pair.
    if (capture_high)
      high_ks_q <= {key_scale_q[1][31:16],key_scale_q[0][31:16]};
    if (clear) weight_tick_q <= 1'b0;
    else if (start_i) weight_tick_q <= 1'b1;
    else if (scan_i) weight_tick_q <= !weight_tick_q;
    if (scan_i && weight_tick_q)
      weight_q <= {weight_q[WEIGHTS-2:0],meta_q[63:32]};
  end
  for (genvar s = 0; s < 4; s++)
    assign bad_scale[s] = (&meta_q[8*s+:8]) || (&ks_q[8*s+:8]);

  // Each lane has two single-port D32 banks. Stagger the high read by
  // five clocks so its S0 can use the registered low result directly.
  // A read is still due after release for each live owner in the tail.
  wire [31:0] low_result = scan_dot(native_data_o[0]);
  wire [1:0][3:0][12:0] terms;
  wire [1:0][1:0] activity;
  for (genvar p = 0; p < 2; p++) begin : g_lane
    localparam bit HIGH = p == 1;
    wire rd = HIGH ? high_rd_q[4] : meta_rd;
    wire [6:0] addr = HIGH ? {owner_q[4].row,owner_q[4].head} : issue_addr;
    wire owner_t capture = HIGH ? owner_q[5] : owner_q[0];
    wire [31:0] scan_c = HIGH ? low_result : 32'd0;
    openbpu4_cim_k64 unit (
      .clk, .native_i, .scan_i, .live_i(capture.live),
      .a_i(native_beat_i.a[p]), .b_i(native_beat_i.b),
      .sa_i(native_beat_i.sa[p]), .sb_i(native_beat_i.sb),
      .c_i(scan_i ? scan_c : native_beat_i.c[p]),
      .qs_i(HIGH ? high_qs_q[4] : meta_q[15:0]),
      .ks_i(HIGH ? high_ks_q[capture.key[0]] : ks_q[15:0]),
      .q_wr_i(q_wr_i && q_slice_i[1] == HIGH), .q_slice_i(q_slice_i[0]),
      .q_addr_i, .q_data_i, .q_rd_i(rd), .read_addr_i(addr),
      .load_key_i(HIGH ? capture_high : capture_low),
      .key_i(key_data_i[255:0]), .key_odd_i(key_data_i[511:256]), .key_sel_i(capture.key[0]),
      .dot_o(native_data_o[p]), .partial_o(terms[p]), .active_o(activity[p])
    );
  end

  // Results at E+6 and E+11 must hit the existing fault and reducer
  // boundaries at E+12 and E+20. Only the low exception bit is needed.
  logic [5:0] low_bad_q;
  logic [8:0][31:0] high_q;
  wire [31:0] high_dot = high_q[8];
  always_ff @(posedge clk) begin
    low_bad_q <= {low_bad_q[4:0],&low_result[30:23]};
    high_q <= {high_q[7:0],scan_dot(native_data_o[1])};
  end

  // Seven arithmetic stages plus a result register. Exactly eight
  // issues separate each odd multiply and its matching even FMA.
  logic [31:0] mf_result, mf_q;
  wire owner_t hi = owner_q[HI];
  wire owner_t mf = owner_q[MF];
  VX_fma_unit_rtl #(
    .MAN_BITS(23), .EXP_BITS(8), .SUBNORM_ENABLE(1), .EXCEPT_ENABLE(1),
    .USE_DSP(1), .LATENCY(F-1)
  ) mul_fma (
    .clk, .reset(clear), .enable(1'b1), .mask(hi.live),
    .op_type(hi.head[0] ? VX_gpu_pkg::INST_FPU_MUL : VX_gpu_pkg::INST_FPU_MADD),
    .fmt(2'b00), .frm(VX_gpu_pkg::INST_FRM_RNE),
    .dataa(high_dot[31] ? 32'd0 : high_dot), .datab(weight_q[WEIGHTS-1]),
    .datac(hi.head[0] ? 32'd0 : mf_q), .result(mf_result), .fflags()
  );
  always_ff @(posedge clk) mf_q <= mf_result;

  // From the first lane ADD of the final batch, form sibling pairs
  // at +10,+11,+14,+15 using the registered returning lane 1 or 3.
  // Pair sums replace lanes 0 and 2. At +24,+25 TOTAL reads the old
  // lane 0 on the same edge as its replacement by the next phase.
  // Each stream owns one key parity. Return even then odd for this row.
  typedef enum logic [1:0] {LANE, PAIR01, PAIR23, TOTAL} op_t;
  typedef struct packed {
    owner_t owner;
    op_t op;
  } add_tag_t;
  logic [24:0] tree_q;
  logic [3:0] tree_phase_q;
  logic tree_bank_q;
  wire lane_issue = mf.valid && !mf.head[0];
  wire first_last = lane_issue && !mf.key[0] && mf.head == (h64_i ? 6'd56 : 6'd24);
  wire pair23 = |tree_q[14:13];
  wire pair_issue = pair23 || (|tree_q[10:9]);
  wire final_issue = |tree_q[24:23];
  wire tree_odd = tree_q[9] || tree_q[13] || tree_q[24];
  wire [3:0] tree_key = {tree_phase_q[3:1],tree_odd};
  wire tree_row = tree_phase_q[0];
  always_ff @(posedge clk) begin
    if (clear) tree_q <= '0;
    else tree_q <= {tree_q[23:0],first_last};
    if (first_last) {tree_bank_q,tree_phase_q} <= {mf.bank,mf.key[3:1],mf.row};
  end

  add_tag_t add_tag;
  add_tag_t [F-1:0] add_tag_q;
  wire add_tag_t wb = add_tag_q[F-1];
  logic [1:0][3:0][31:0] lanes_q;
  logic [31:0] lhs, rhs, add_result, add_q;
  always_comb begin
    add_tag.owner = mf;
    add_tag.owner.valid = lane_issue;
    add_tag.owner.live = lane_issue && mf.live;
    add_tag.op = LANE;
    lhs = mf.head[5:3] == 0 ? 32'd0 : lanes_q[mf.key[0]][mf.head[2:1]];
    rhs = mf_q;
    if (pair_issue || final_issue) begin
      add_tag.owner = {1'b1,live(tree_bank_q,tree_key,tree_row),tree_bank_q,tree_key,tree_row,
                       h64_i ? 6'd63 : 6'd31};
      if (final_issue) begin
        add_tag.op = TOTAL;
        lhs = lanes_q[tree_odd][0];
        rhs = lanes_q[tree_odd][2];
      end else begin
        add_tag.op = pair23 ? PAIR23 : PAIR01;
        lhs = lanes_q[tree_odd][{pair23,1'b0}];
        rhs = add_q;
      end
    end
  end
  VX_fma_unit_rtl #(
    .MAN_BITS(23), .EXP_BITS(8), .SUBNORM_ENABLE(1), .EXCEPT_ENABLE(1),
    .USE_DSP(1), .LATENCY(F-1)
  ) acc_add (
    .clk, .reset(clear), .enable(1'b1), .mask(add_tag.owner.live),
`ifdef VERILATOR
    // Avoid V3Gate in Verilator 5.020 for a constant ADD opcode next
    // to a dynamic MUL/FMA instance. Only masked cycles can use MUL.
    .op_type(add_tag.owner.valid ? VX_gpu_pkg::INST_FPU_ADD : VX_gpu_pkg::INST_FPU_MUL),
`else
    .op_type(VX_gpu_pkg::INST_FPU_ADD),
`endif
    .fmt(2'b00), .frm(VX_gpu_pkg::INST_FRM_RNE),
    .dataa(lhs), .datab(rhs), .datac(32'd0), .result(add_result), .fflags()
  );
  wire [1:0] wb_lane = wb.op == LANE ? wb.owner.head[2:1] : {wb.op == PAIR23,1'b0};
  always_ff @(posedge clk) begin
    if (clear) add_tag_q <= '0;
    else add_tag_q <= {add_tag_q[F-2:0],add_tag};
    add_q <= add_result;
    if (wb.owner.live && wb.op != TOTAL)
      lanes_q[wb.owner.key[0]][wb_lane] <= add_q;
  end

  // Report the oldest failing live operation, before any abort gate.
  owner_t fault_owner;
  always_comb begin
    fault_owner = '0;
    if (owner_q[0].live && ((|bad_scale) || (&meta_q[62:55]))) fault_owner = owner_q[0];
    if (owner_q[LO].live && low_bad_q[5]) fault_owner = owner_q[LO];
    if (hi.live && (&high_dot[30:23])) fault_owner = hi;
    if (mf.live && (&mf_q[30:23])) fault_owner = mf;
    if (wb.owner.live && (&add_q[30:23])) fault_owner = wb.owner;
  end
  assign fault_o = fault_owner.valid;
  assign fault_id_o = {group_of(fault_owner.bank),fault_owner.key};
  assign fault_row_o = fault_owner.row;
  assign fault_head_o = fault_owner.head;

  wire rank_slot = wb.owner.valid && wb.op == TOTAL;
  assign done_o = rank_slot && wb.owner.key[0] &&
                  (STREAMING ? tail_q : (&wb.owner.key[3:1]) && wb.owner.row);
  assign rank_valid_o = rank_slot && wb.owner.live;
  assign rank_row_o = wb.owner.row;
  assign rank_id_o = {group_of(wb.owner.bank),wb.owner.key};
  assign rank_o = add_q[31] && (|add_q[30:0]) ? ~add_q : {1'b1,add_q[30:0]};

`ifndef SYNTHESIS
  // Align passive observations for the cycle and arithmetic oracles.
  logic [5:0][31:0] low_q;
  logic [4:0][3:0][12:0] terms_q;
  logic [4:0][1:0] activity_q;
  wire [31:0] low_dot = low_q[5];
  wire [7:0][12:0] partial = {terms[1],terms_q[4]};
  wire [3:0] active = {activity[1],activity_q[4]};
  always_ff @(posedge clk) begin
    low_q <= {low_q[4:0],low_result};
    terms_q <= {terms_q[3:0],terms[0]};
    activity_q <= {activity_q[3:0],activity[0]};
  end

  logic active_q, overlap_q;
  logic [11:0] age_q;
  logic [53:0] retire_q;
  wire owner_t previous = capture_low ? owner_q[0] : owner_q[5];
  always_ff @(posedge clk) begin
    if (clear) begin
      active_q <= 1'b0;
      overlap_q <= 1'b0;
      age_q <= '0;
      retire_q <= '0;
    end else begin
      retire_q <= {retire_q[52:0],end_group};
      assert (done_o == retire_q[53]);
      assert (!(done_o && (start_i || end_group)));
      if (low_rd) assert (|incoming_rows);
      if (STREAMING && issue_o) assert (live(bank_q,even_key,phase_q[0]));
      assert (!(native_i && scan_i));
      assert (!active_q || scan_i);
      assert (!(q_wr_i && high_rd_q[4]));
      if (live_o && slot[0])
        assert (high_rd_q[0] && {owner_q[0].row,owner_q[0].head} == issue_addr);
      if (issue_o) assert (weight_tick_q == slot[0]);
      if (issue_o && !slot[0]) assert (!live_o || meta_rd);
      assert ($onehot0({q_wr_i,scale_wr_i,weight_wr_i,issue_o}));
      assert ($onehot0({lane_issue,pair_issue,final_issue}));
      if (start_i) begin
        assert (!active_q || (chain_o && !overlap_q));
        if (active_q) begin
          assert (!age_q[0]);
          assert (running_q || (|retire_q[52:8]));
        end
        overlap_q <= active_q;
        active_q <= 1'b1;
        age_q <= 12'd1;
      end else if (active_q) age_q <= age_q + 12'd1;
      if (!STREAMING && release_o) assert (age_q == (h64_i ? 12'd1799 : 12'd903));
      assert ($onehot0({scale_rd,low_rd,high_rd}));
      if (prime_q && overlap_q) assert (group_i == groups_q[bank_q] + GroupBits'(1));
      if ((capture_low || capture_high) && |phase_q[3:1]) begin
        assert (previous.valid && previous.key == even_key - 4'd2);
        assert (previous.row || (STREAMING && !live(previous.bank,previous.key,1'b1)));
      end
      if (pair_issue) begin
        assert (wb.owner.valid && wb.op == LANE && wb.owner.live == add_tag.owner.live);
        assert (wb.owner.row == tree_row && wb.owner.key == tree_key);
        assert (wb.owner.head[2:0] == {pair23,2'b10});
      end
      if (hi.valid && !hi.head[0]) begin
        assert (mf.valid && mf.head == hi.head + 6'd1 && mf.key == hi.key &&
                mf.row == hi.row && mf.live == hi.live);
      end
      if (first_last) assert (!(|tree_q));
      if (rank_slot) assert (active_q && wb.owner.live == live(wb.owner.bank,wb.owner.key,wb.owner.row));
      if (done_o) begin
        if (!STREAMING) assert (age_q == (h64_i ? 12'd2103 : 12'd1079));
        active_q <= overlap_q;
        overlap_q <= 1'b0;
      end
    end
  end
`endif
endmodule
