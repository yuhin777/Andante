// One grouped UE8M0 lane. The caller owns the valid history and supplies
// the selected C, including the registered low-to-high feedback on scans.
// Sample a native beat or a live scan pair at T, return FP32 at T+5.
module openbpu4_cim_k64 (
  input logic clk,
  input logic native_i,
  input logic [255:0] a_i, b_i,
  input logic [15:0] sa_i, sb_i,
  input logic [31:0] c_i,
  input logic scan_i, live_i,
  input logic [15:0] qs_i, ks_i,
  input logic q_wr_i, q_slice_i,
  input logic [6:0] q_addr_i,
  input logic [127:0] q_data_i,
  input logic q_rd_i,
  input logic [6:0] read_addr_i,
  input logic load_key_i,
  input logic [255:0] key_i, key_odd_i,
  input logic key_sel_i,
  output logic [31:0] dot_o,
  output logic [3:0][12:0] partial_o,
  output logic [1:0] active_o
);
  // S0. The group select is stable before capture. Only the clock enable
  // depends on acceptance. Use bias 254 for all three exponents.
  wire fire = native_i || live_i;
  wire [15:0] sa = scan_i ? qs_i : sa_i;
  wire [15:0] sb = scan_i ? ks_i : sb_i;
  wire [1:0] bad, active;
  wire [3:0][12:0] sign_mag;
  logic [1:0][8:0] scale_q;
  for (genvar s = 0; s < 2; s++) begin : g_slice
    openbpu4_cim_d32 slice (
      .clk, .scan_i, .fire_i(fire),
      .a_i(a_i[128*s+:128]), .b_i(b_i[128*s+:128]),
      .write_i(q_wr_i && q_slice_i == 1'(s)), .read_i(q_rd_i),
      .addr_i(q_rd_i ? read_addr_i : q_addr_i), .data_i(q_data_i),
      .load_key_i, .key_i(key_i[128*s+:128]), .key_odd_i(key_odd_i[128*s+:128]), .key_sel_i,
      .active_o(active[s]), .sign_mag_o(sign_mag[2*s+:2])
    );
    wire [7:0] qa = sa[8*s+:8];
    wire [7:0] kb = sb[8*s+:8];
    assign bad[s] = (&qa) || (&kb);
    always_ff @(posedge clk)
      if (fire) scale_q[s] <= {1'b0,qa} + {1'b0,kb};
  end

  typedef enum logic [1:0] {NORMAL, POS_INF, NEG_INF, QUIET_NAN} special_t;
  special_t special_q, special1_q, special2_q, special3_q;
  wire [7:0] ef = c_i[30:23];
  logic [8:0] ce_q;
  logic [23:0] cm_q;
  logic cs_q;
  always_ff @(posedge clk) begin
    if (fire) begin
      ce_q <= ((|ef) ? {1'b0,ef} : 9'd1) + 9'd127;
      cm_q <= {|ef,c_i[22:0]};
      cs_q <= c_i[31];
      if ((|bad) || ((&ef) && (|c_i[22:0]))) special_q <= QUIET_NAN;
      else if ((&ef) && c_i[31]) special_q <= NEG_INF;
      else if (&ef) special_q <= POS_INF;
      else special_q <= NORMAL;
    end
  end

  // S1. D16 sums in the local banks run alongside this maximum. An active
  // block can cancel exactly. A zero C still contributes exponent -126.
  wire [8:0] u0 = active[0] ? scale_q[0] : 9'd0;
  wire [8:0] u1 = active[1] ? scale_q[1] : 9'd0;
  wire [8:0] block_max = u0 > u1 ? u0 : u1;
  logic [1:0][8:0] u_q;
  logic [8:0] max_q, c_exp_q;
  logic [23:0] c_mag_q;
  logic c_sign_q;
  always_ff @(posedge clk) begin
    max_q <= block_max > ce_q ? block_max : ce_q;
    u_q <= {u1,u0};
    c_exp_q <= ce_q;
    c_mag_q <= cm_q;
    c_sign_q <= cs_q;
    special1_q <= special_q;
    active_o <= active;
  end

  // S2. Each signed D16 term truncates independently toward zero. Shift
  // magnitudes first, then conditionally invert including a leading zero.
  function automatic logic [5:0] distance(input logic [8:0] hi, lo);
    logic [8:0] d;
    d = hi - lo;
    return d >= 9'd45 ? 6'd45 : d[5:0];
  endfunction

  logic [3:0][45:0] aligned_q;
  logic [36:0] c_aligned_q;
  logic [2:0] correction_q;
  logic signed [9:0] base_q, base3_q;
  wire [1:0][5:0] shift;
  wire [3:0] neg;
  for (genvar s = 0; s < 2; s++) begin : g_distance
    assign shift[s] = distance(max_q, u_q[s]);
  end
  for (genvar i = 0; i < 4; i++) begin : g_term
    assign neg[i] = sign_mag[i][12];
    wire [11:0] mag = sign_mag[i][11:0];
    wire [44:0] shifted = {mag,33'd0} >> shift[i/2];
    always_ff @(posedge clk) aligned_q[i] <= {1'b0,shifted} ^ {46{neg[i]}};
    // Passive signed observation at T+2. The datapath retains sign/magnitude.
    assign partial_o[i] = neg[i] ? -{1'b0,mag} : {1'b0,mag};
  end
  wire [35:0] c_shifted = {c_mag_q,12'd0} >> distance(max_q,c_exp_q);
  always_ff @(posedge clk) begin
    c_aligned_q <= {1'b0,c_shifted} ^ {37{c_sign_q}};
    correction_q <= (3'(neg[0]) + 3'(neg[1])) + (3'(neg[2]) + 3'(neg[3])) + 3'(c_sign_q);
    base_q <= $signed({1'b0,max_q}) - 10'sd289;
    special2_q <= special1_q;
  end

  // S3. The sixth input restores all five two's-complement corrections,
  // including terms truncated to zero. The exact sum fits 48 signed bits.
  wire [5:0][47:0] terms;
  for (genvar i = 0; i < 4; i++) begin : g_extend
    assign terms[i] = 48'($signed(aligned_q[i]));
  end
  assign terms[4] = 48'($signed(c_aligned_q));
  assign terms[5] = {45'd0,correction_q};
  wire signed [47:0] sum;
  logic signed [47:0] sum_q;
  blackwell_dot_signed_reduce_tree #(
    .TERM_N(6), .TERM_W(48), .SUM_W(48), .CARRY_SAVE(1'b1)
  ) reduce_sum (
    .term_flat_i(terms), .sum_o(sum)
  );
  always_ff @(posedge clk) begin
    sum_q <= sum;
    base3_q <= base_q;
    special3_q <= special2_q;
  end

  // S4. Preserve signed underflow, exact cancellation to +0 and native
  // special values. The owner checks each live scan result for faults.
  wire [31:0] packed_fp32;
  blackwell_dot_fp32_pack #(.SUM_W(48), .CANONICAL_ZERO(1'b0)) pack_result (
    .sum(sum_q), .base_exp(base3_q), .special_valid(special3_q != NORMAL),
    .special_result(special3_q == QUIET_NAN ? 32'h7fff_ffff :
                    {special3_q == NEG_INF,8'hff,23'd0}),
    .result(packed_fp32)
  );
  always_ff @(posedge clk) dot_o <= packed_fp32;
endmodule
