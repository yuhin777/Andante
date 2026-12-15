// Two-row scorer. Each accepted group owns the Q array and one key slot.
// start_i samples the first key read. done_o is the last rank slot, even
// when masked. The owner holds group_i, bounds_i and h64_i through done_o.
module openbpu4_fold_score (
  input  logic clk, rst_n, clear_i,
  input  logic q_wr_i,
  input  logic [6:0] q_addr_i,
  input  logic [1:0] q_slice_i,
  input  logic [127:0] q_data_i,
  input  logic scale_wr_i, weight_wr_i,
  input  logic start_i, h64_i,
  input  logic [14:0] group_i,
  input  logic [1:0][19:0] bounds_i,
  input  logic [511:0] key_data_i,
  output logic key_rd_o,
  output logic [4:0] key_line_o,
  output logic release_o, rank_valid_o, rank_row_o,
  output logic [18:0] rank_id_o,
  output logic [31:0] rank_o,
  output logic done_o, fault_o, fault_row_o,
  output logic [18:0] fault_id_o,
  output logic [5:0] fault_head_o,
  output logic issue_o, live_o
);
  typedef struct packed {
    logic valid, live;
    logic [3:0] key;
    logic row;
    logic [5:0] head;
  } owner_t;

  function automatic logic live(input logic [3:0] key, input logic row);
    return {1'b0,group_i,key} < bounds_i[row];
  endfunction

  wire clear = !rst_n || clear_i;
  logic running_q;
  logic [7:0] step_q;
  logic [3:0] key_q;
  logic [31:0] key_scale_q;
  wire [6:0] slot = step_q[6:0] - 7'd4;
  wire [5:0] head = {slot[6:4],slot[2:1],~slot[3]};
  wire [6:0] issue_addr = {slot[0],head};
  wire last_issue = issue_o && step_q == (h64_i ? 8'd131 : 8'd67);
  assign key_rd_o = start_i || (running_q && step_q < 8'd3);
  assign key_line_o = start_i ? 5'd0 : step_q == 8'd2 ? 5'd16 :
                      {1'b0,step_q[0],key_q[3:1]};
  assign issue_o = running_q && step_q >= 8'd4;
  assign live_o = issue_o && live(key_q,slot[0]);
  assign release_o = last_issue && (&key_q);

  // Retain each half-plane once, on its return edge. A final issue at
  // E consumes the old K through E+1. The next low pair loads at E+2.
  wire [255:0] key_pair = key_q[0] ? key_data_i[511:256] : key_data_i[255:0];
  wire key_return = running_q && !start_i && !clear;
  always_ff @(posedge clk) begin
    if (clear) begin
      running_q <= 1'b0;
      step_q <= '0;
      key_q <= '0;
    end else if (start_i) begin
      running_q <= 1'b1;
      step_q <= 8'd1;
      key_q <= '0;
    end else if (running_q) begin
      if (step_q == 8'd3) key_scale_q <= key_data_i[32*key_q+:32];
      step_q <= last_issue ? 8'd0 : step_q + 8'd1;
      if (last_issue) begin
        key_q <= key_q + 4'd1;
        running_q <= !release_o;
      end
    end
  end

  // Dot owner and weight advance at II=1. Only valid bits require a
  // reset. Metadata writes address one half of a single logical word.
  localparam int D = 4, A = 8, F = 8;
  localparam int LO = D+A-1, HI = D+2*A-1, MF = HI+F;
  owner_t [MF:0] owner_q;
  wire owner_t issue_owner = {issue_o,live_o,key_q,slot[0],head};
  logic [63:0] metadata [0:127];
  logic [63:0] meta_q;
  logic [31:0] ks_q;
  logic [HI:1][31:0] weight_q;
  logic [D-1:1][3:0][9:0] exponent_q;
  logic [3:0] bad_scale;
  always_ff @(posedge clk) begin
    if (clear) owner_q <= '0;
    else owner_q <= {owner_q[MF-1:0],issue_owner};
    if (scale_wr_i) metadata[q_addr_i][31:0] <= q_data_i[31:0];
    else if (weight_wr_i) metadata[q_addr_i][63:32] <= q_data_i[31:0];
    else if (live_o) begin
      meta_q <= metadata[issue_addr];
      ks_q <= key_scale_q;
    end
    weight_q <= {weight_q[HI-1:1],meta_q[63:32]};
  end
  logic [3:0][1:0][12:0] partial;
  logic [3:0] active;
  for (genvar s = 0; s < 4; s++) begin : g_slice
    wire [7:0] qs = meta_q[8*s+:8];
    wire [7:0] ks = ks_q[8*s+:8];
    assign bad_scale[s] = (&qs) || (&ks);
    always_ff @(posedge clk) begin
      exponent_q[1][s] <= {2'd0,qs} + {2'd0,ks} - 10'd254;
      for (int j = 2; j < D; j++) exponent_q[j][s] <= exponent_q[j-1][s];
    end
    openbpu4_fold_score_slice slice (
      .clk, .write_i(q_wr_i && q_slice_i == 2'(s)), .read_i(live_o),
      .addr_i(live_o ? issue_addr : q_addr_i), .data_i(q_data_i),
      .load_key_i(key_return && step_q == (s < 2 ? 8'd1 : 8'd2)),
      .key_i(key_pair[128*(s%2)+:128]),
      .active_o(active[s]), .partial_o(partial[s])
    );
  end

  // The high four terms must meet the FP32 low result of the *same*
  // issue. Never align the two halves to a shared exponent.
  logic [A-1:0][3:0][12:0] upper_q;
  logic [A-1:0][1:0][9:0] upper_exp_q;
  logic [A-1:0][1:0] upper_active_q;
  logic [31:0] low_dot, high_dot;
  always_ff @(posedge clk) begin
    upper_q <= {upper_q[A-2:0],partial[3:2]};
    upper_exp_q <= {upper_exp_q[A-2:0],exponent_q[D-1][3:2]};
    upper_active_q <= {upper_active_q[A-2:0],active[3:2]};
  end
  openbpu4_fold_score_k64 low (
    .clk, .partial_i(partial[1:0]), .active_i(active[1:0]),
    .exp_i(exponent_q[D-1][1:0]), .c_i(32'd0), .dot_o(low_dot)
  );
  openbpu4_fold_score_k64 high (
    .clk, .partial_i(upper_q[A-1]), .active_i(upper_active_q[A-1]),
    .exp_i(upper_exp_q[A-1]), .c_i(low_dot), .dot_o(high_dot)
  );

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
    .dataa(high_dot[31] ? 32'd0 : high_dot), .datab(weight_q[HI]),
    .datac(hi.head[0] ? 32'd0 : mf_q), .result(mf_result), .fflags()
  );
  always_ff @(posedge clk) mf_q <= mf_result;

  // Launch the four partial tree sums 16..19 clocks after the first
  // lane ADD of the last batch, then the two finals at +28 and +29.
  // The tree drains before the next key needs this marker.
  typedef enum logic [1:0] {LANE, PAIR01, PAIR23, TOTAL} op_t;
  typedef struct packed {
    owner_t owner;
    op_t op;
  } add_tag_t;
  logic [28:0] tree_q;
  logic [3:0] tree_key_q;
  wire lane_issue = mf.valid && !mf.head[0];
  wire first_last = lane_issue && !mf.row && mf.head == (h64_i ? 6'd56 : 6'd24);
  wire pair_issue = |tree_q[18:15];
  wire final_issue = |tree_q[28:27];
  wire tree_row = tree_q[16] || tree_q[18] || tree_q[28];
  always_ff @(posedge clk) begin
    if (clear) tree_q <= '0;
    else tree_q <= {tree_q[27:0],first_last};
    if (first_last) tree_key_q <= mf.key;
  end

  add_tag_t add_tag;
  add_tag_t [F-1:0] add_tag_q;
  wire add_tag_t wb = add_tag_q[F-1];
  logic [1:0][3:0][31:0] lanes_q;
  logic [1:0][1:0][31:0] sums_q;
  logic [31:0] lhs, rhs, add_result, add_q;
  always_comb begin
    add_tag.owner = mf;
    add_tag.owner.valid = lane_issue;
    add_tag.owner.live = lane_issue && mf.live;
    add_tag.op = LANE;
    lhs = mf.head[5:3] == 0 ? 32'd0 : lanes_q[mf.row][mf.head[2:1]];
    rhs = mf_q;
    if (pair_issue || final_issue) begin
      add_tag.owner = {1'b1,live(tree_key_q,tree_row),tree_key_q,tree_row,
                       h64_i ? 6'd63 : 6'd31};
      if (final_issue) begin
        add_tag.op = TOTAL;
        lhs = sums_q[tree_row][0];
        rhs = sums_q[tree_row][1];
      end else if (|tree_q[18:17]) begin
        add_tag.op = PAIR23;
        lhs = lanes_q[tree_row][2];
        rhs = lanes_q[tree_row][3];
      end else begin
        add_tag.op = PAIR01;
        lhs = lanes_q[tree_row][0];
        rhs = lanes_q[tree_row][1];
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
  always_ff @(posedge clk) begin
    if (clear) add_tag_q <= '0;
    else add_tag_q <= {add_tag_q[F-2:0],add_tag};
    add_q <= add_result;
    if (wb.owner.live) begin
      case (wb.op)
        LANE: lanes_q[wb.owner.row][wb.owner.head[2:1]] <= add_q;
        PAIR01: sums_q[wb.owner.row][0] <= add_q;
        PAIR23: sums_q[wb.owner.row][1] <= add_q;
        default: ;
      endcase
    end
  end

  // Report the oldest failing live operation, before any abort gate.
  owner_t fault_owner;
  always_comb begin
    fault_owner = '0;
    if (owner_q[0].live && ((|bad_scale) || (&meta_q[62:55]))) fault_owner = owner_q[0];
    if (owner_q[LO].live && (&low_dot[30:23])) fault_owner = owner_q[LO];
    if (hi.live && (&high_dot[30:23])) fault_owner = hi;
    if (mf.live && (&mf_q[30:23])) fault_owner = mf;
    if (wb.owner.live && (&add_q[30:23])) fault_owner = wb.owner;
  end
  assign fault_o = fault_owner.valid;
  assign fault_id_o = {group_i,fault_owner.key};
  assign fault_row_o = fault_owner.row;
  assign fault_head_o = fault_owner.head;

  wire rank_slot = wb.owner.valid && wb.op == TOTAL;
  assign done_o = rank_slot && (&wb.owner.key) && wb.owner.row;
  assign rank_valid_o = rank_slot && wb.owner.live;
  assign rank_row_o = wb.owner.row;
  assign rank_id_o = {group_i,wb.owner.key};
  assign rank_o = add_q[31] && (|add_q[30:0]) ? ~add_q : {1'b1,add_q[30:0]};

`ifndef SYNTHESIS
  logic active_q;
  logic [11:0] age_q;
  always_ff @(posedge clk) begin
    if (clear) begin
      active_q <= 1'b0;
      age_q <= '0;
    end else begin
      assert ($onehot0({q_wr_i,scale_wr_i,weight_wr_i,issue_o}));
      assert ($onehot0({lane_issue,pair_issue,final_issue}));
      if (start_i) begin
        assert (!active_q);
        active_q <= 1'b1;
        age_q <= 12'd1;
      end else if (active_q) age_q <= age_q + 12'd1;
      if (release_o) assert (age_q == (h64_i ? 12'd2111 : 12'd1087));
      if (hi.valid && !hi.head[0]) begin
        assert (mf.valid && mf.head == hi.head + 6'd1 && mf.key == hi.key &&
                mf.row == hi.row && mf.live == hi.live);
      end
      if (first_last) assert (!(|tree_q));
      if (rank_slot) assert (active_q && wb.owner.live == live(wb.owner.key,wb.owner.row));
      if (done_o) begin
        assert (age_q == (h64_i ? 12'd2169 : 12'd1145));
        active_q <= 1'b0;
      end
    end
  end
`endif
endmodule

// One synchronous 1RW Q array and one retained K word per D32. Parent
// owner_q[3].live qualifies the output. Clear invalidates ownership and
// does not require a reset or a second valid pipeline in the slice.
module openbpu4_fold_score_slice (
  input logic clk, write_i, read_i, load_key_i,
  input logic [6:0] addr_i,
  input logic [127:0] data_i, key_i,
  output logic active_o,
  output logic [1:0][12:0] partial_o
);
  logic [127:0] rows [0:127];
  logic [127:0] resident_q, key_q;
  wire signed [8:0] term [0:31];
  wire [31:0] nonzero;
  logic signed [10:0] quad_q [0:7];
  logic [1:0][12:0] sum_q;
  logic quad_active_q, sum_active_q;

  // E2M1 absolute values in half units are 0, 1, 2, 3, 4, 6, 8, 12.
  // Both exponent codes 0 and 1 use an unshifted significand.
  function automatic logic [1:0] offset(input logic [1:0] e);
    return {&e,e == 2'd2};
  endfunction

  for (genvar i = 0; i < 32; i++) begin : g_lane
    wire [3:0] q = resident_q[4*i+:4];
    wire [3:0] k = key_q[4*i+:4];
    wire [1:0] a = {|q[2:1],q[0]};
    wire [1:0] b = {|k[2:1],k[0]};
    wire [2:0] shift = {1'b0,offset(q[2:1])} + {1'b0,offset(k[2:1])};
    logic [3:0] mag;
    always_comb begin
      case (a)
        2'd1: mag = {2'b00,b};
        2'd2: mag = {1'b0,b,1'b0};
        2'd3: mag = {2'b00,b} + {1'b0,b,1'b0};
        default: mag = 4'd0;
      endcase
    end
    wire signed [4:0] small_product = (q[3] ^ k[3]) ?
        -$signed({1'b0,mag}) : $signed({1'b0,mag});
    assign term[i] = (|b) ? ($signed({{4{small_product[4]}},small_product}) <<< shift) : 9'sd0;
    // A zero sum can still be active. Ignore the signs of both zeros.
    assign nonzero[i] = (|a) && (|b);
  end

  always_ff @(posedge clk) begin
    // E. Retain the full Q word across idle and programming cycles.
    if (write_i) rows[addr_i] <= data_i;
    else if (read_i) resident_q <= rows[addr_i];
    if (load_key_i) key_q <= key_i;

    // E+1 and E+2. Exact signed bounds are 576 and 2304 quarter units.
    for (int i = 0; i < 8; i++)
      quad_q[i] <= (11'(term[4*i]) + 11'(term[4*i+1])) +
                   (11'(term[4*i+2]) + 11'(term[4*i+3]));
    for (int i = 0; i < 2; i++)
      sum_q[i] <= (13'(quad_q[4*i]) + 13'(quad_q[4*i+1])) +
                  (13'(quad_q[4*i+2]) + 13'(quad_q[4*i+3]));
    quad_active_q <= |nonzero;
    sum_active_q <= quad_active_q;

    // E+3. Keep both D16 truncation inputs aligned for sampling at E+4.
    partial_o <= sum_q;
    active_o <= sum_active_q;
  end
endmodule

// II=1 grouped UE8M0 K64. Truncate each signed term independently in
// units of 2^(E-35), then truncate once more when packing FP32. Invalid
// metadata or nonfinite low results fault at the owner in the parent.
module openbpu4_fold_score_k64 (
  input logic clk,
  input logic [3:0][12:0] partial_i,
  input logic [1:0] active_i,
  input logic [1:0][9:0] exp_i,
  input logic [31:0] c_i,
  output logic [31:0] dot_o
);
  typedef logic signed [9:0] exp_t;
  typedef logic signed [47:0] sum_t;
  exp_t c_exp, block_exp, emax;
  exp_t e_q [1:6];
  exp_t block_q [0:1];
  exp_t c_exp_q;
  logic [3:0][11:0] mag_q, mag_delay_q;
  logic [23:0] c_mag_q, c_delay_q;
  logic [4:0] sign_q, sign_delay_q, sign_align_q;
  logic [2:0][5:0] distance_q;
  logic [3:0][44:0] shifted_q;
  logic [35:0] c_shifted_q;
  sum_t pair_q [0:1];
  sum_t c_signed_q, c_signed_delay_q, four_q, sum_q;

  // Zero and subnormal C both contribute exponent -126. Activity is
  // independent of cancellation within each 32-term block.
  always_comb begin
    c_exp = (|c_i[30:23]) ? exp_t'({2'd0,c_i[30:23]}) - 10'sd127 : -10'sd126;
    block_exp = active_i[0] ? exp_t'(exp_i[0]) : -10'sd254;
    if (active_i[1] && exp_t'(exp_i[1]) > block_exp) block_exp = exp_t'(exp_i[1]);
    emax = c_exp > block_exp ? c_exp : block_exp;
  end
  function automatic logic [5:0] distance(input exp_t high, low);
    logic signed [10:0] d;
    d = 11'(high) - 11'(low);
    return (d < 0 || d > 11'sd45) ? 6'd45 : d[5:0];
  endfunction
  function automatic sum_t apply_sign(input logic sign_bit, input logic [44:0] mag);
    return sign_bit ? -sum_t'({3'b0,mag}) : sum_t'({3'b0,mag});
  endfunction
  always_ff @(posedge clk) begin
    // 1. Decode and select E. Each magnitude is at most 2,304.
    e_q[1] <= emax;
    for (int i = 2; i <= 6; i++) e_q[i] <= e_q[i-1];
    c_exp_q <= c_exp;
    c_mag_q <= {|c_i[30:23],c_i[22:0]};
    sign_q[4] <= c_i[31];
    for (int i = 0; i < 2; i++) block_q[i] <= exp_t'(exp_i[i]);
    for (int i = 0; i < 4; i++) begin
      sign_q[i] <= partial_i[i][12];
      mag_q[i] <= partial_i[i][12] ? -partial_i[i][11:0] : partial_i[i][11:0];
    end
    // 2. Saturate large distances before the variable shifters.
    for (int i = 0; i < 2; i++) distance_q[i] <= distance(e_q[1],block_q[i]);
    distance_q[2] <= distance(e_q[1],c_exp_q);
    mag_delay_q <= mag_q;
    c_delay_q <= c_mag_q;
    sign_delay_q <= sign_q;
    // 3. Shifting magnitudes, including negative terms, rounds to zero.
    for (int i = 0; i < 4; i++)
      shifted_q[i] <= {mag_delay_q[i],33'd0} >> distance_q[i/2];
    c_shifted_q <= {c_delay_q,12'd0} >> distance_q[2];
    sign_align_q <= sign_delay_q;
    // 4..6. Four aligned partials plus C fit in 48 signed bits.
    for (int i = 0; i < 2; i++)
      pair_q[i] <= apply_sign(sign_align_q[2*i],shifted_q[2*i]) +
                   apply_sign(sign_align_q[2*i+1],shifted_q[2*i+1]);
    c_signed_q <= apply_sign(sign_align_q[4],{9'd0,c_shifted_q});
    four_q <= pair_q[0] + pair_q[1];
    c_signed_delay_q <= c_signed_q;
    sum_q <= four_q + c_signed_delay_q;
  end

  // 7. Compute the sign and magnitude before normalization. A zero
  // result from cancellation is +0. Tiny negative values retain sign.
  logic [47:0] magnitude;
  logic [47:0] abs_q;
  logic negative_q;
  logic [5:0] top, top_q;
  exp_t unbiased, unbiased_q;
  always_comb begin
    magnitude = $unsigned(sum_q[47] ? -sum_q : sum_q);
    top = '0;
    // Six independent byte encoders shorten the path following abs().
    for (int b = 0; b < 6; b++) begin
      logic [2:0] bit_index;
      bit_index = 3'd0;
      for (int j = 1; j < 8; j++) if (magnitude[8*b+j]) bit_index = 3'(j);
      if (|magnitude[8*b+:8]) top = {3'(b),bit_index};
    end
    unbiased = e_q[6] + exp_t'({4'd0,top}) - 10'sd35;
  end
  always_ff @(posedge clk) begin
    abs_q <= magnitude;
    top_q <= top;
    negative_q <= sum_q[47];
    unbiased_q <= unbiased;
  end
  // 8. The hidden bit belongs at bit 23 for normals. A subnormal
  // right-shifts by a further -126-unbiased positions.
  exp_t shift;
  logic [22:0] fraction;
  always_comb begin
    shift = exp_t'({4'd0,top_q}) - 10'sd23;
    if (unbiased_q < -10'sd126) shift = shift - 10'sd126 - unbiased_q;
    fraction = shift < 0 ? 23'(abs_q << 6'(-shift)) : 23'(abs_q >> 6'(shift));
  end
  always_ff @(posedge clk) begin
    if (!(|abs_q) || unbiased_q < -10'sd149) dot_o <= {negative_q,31'd0};
    else if (unbiased_q > 10'sd127) dot_o <= {negative_q,8'hff,23'd0};
    else if (unbiased_q < -10'sd126) dot_o <= {negative_q,8'd0,fraction};
    else dot_o <= {negative_q,8'(unbiased_q + 10'sd127),fraction};
  end
endmodule
