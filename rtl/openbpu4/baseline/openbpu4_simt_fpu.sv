// Each active lane issues once. Divides can finish on different edges, so
// transaction state (including the rounding mode) outlives the first result.
module openbpu4_simt_fpu (
  input  logic clk, rst_n, start_i, accept_i,
  input  logic [31:0] instr_i,
  input  logic [2:0] frm_i,
  input  logic [7:0] mask_i,
  input  logic [7:0][63:0] a_i, b_i, c_i,
  output logic legal_o, src_int_o, dst_int_o, uses_b_o, uses_c_o,
  output logic busy_o, done_o,
  output logic [7:0][63:0] result_o,
  output logic [4:0] flags_o
);
  localparam logic [1:0] Mac = 0, Div = 1, Cmp = 2, Cvt = 3;
  logic [1:0] unit_sel, unit_q;
  logic [6:0] func, func_q;
  logic [2:0] rm, rm_q;
  logic [7:0] pending_q, sent_q, valid, ready, done;
  logic [7:0][63:0] a_q, b_q, c_q, result;
  logic [7:0][4:0] flags;
  logic [4:0] accrued, flags_q;
  logic use_rm, move_word, move_word_q, done_hold_q, done_now;
  wire dbl = instr_i[25];
  wire [2:0] f3 = instr_i[14:12];
  wire [4:0] rs2 = instr_i[24:20];

  always_comb begin
    legal_o = !instr_i[26];
    src_int_o = 1'b0;
    dst_int_o = 1'b0;
    uses_b_o = 1'b1;
    uses_c_o = instr_i[6:0] != 7'h53;
    move_word = 1'b0;
    unit_sel = Mac;
    rm = f3 == 7 ? frm_i : f3;
    use_rm = 1'b1;
    func = '0;
    if (uses_c_o) begin
      // NutCore applies negation to the entire product-plus-addend.
      func = {~dbl, 2'b0, instr_i[3], 2'b11, instr_i[2] ^ instr_i[3]};
    end else begin
      case (instr_i[31:27])
        5'h00: func = {~dbl, 6'h02};
        5'h01: func = {~dbl, 6'h03};
        5'h02: func = {~dbl, 6'h04};
        5'h03: begin unit_sel = Div; func = {~dbl, 6'h02}; end
        5'h0b: begin
          unit_sel = Div;
          func = {~dbl, 6'h01};
          uses_b_o = 1'b0;
          if (rs2 != 0) legal_o = 1'b0;
        end
        5'h04: begin
          unit_sel = Cvt;
          use_rm = 1'b0;
          func = {dbl, 1'b1, f3[1:0], 3'b100};
          if (f3 > 2) legal_o = 1'b0;
        end
        5'h05: begin
          unit_sel = Cmp;
          use_rm = 1'b0;
          func = {~dbl, 4'b0, f3[0], ~f3[0]};
          if (f3 > 1) legal_o = 1'b0;
        end
        5'h08: begin
          unit_sel = Cvt;
          uses_b_o = 1'b0;
          func = {dbl, 6'h04};
          if (rs2 != {4'b0, ~dbl}) legal_o = 1'b0;
        end
        5'h14: begin
          unit_sel = Cmp;
          use_rm = 1'b0;
          dst_int_o = 1'b1;
          func = {~dbl, 2'b0, ~f3[1], ~f3[0], 2'b0};
          if (f3 > 2) legal_o = 1'b0;
        end
        5'h18, 5'h1a: begin
          unit_sel = Cvt;
          uses_b_o = 1'b0;
          src_int_o = instr_i[28];
          dst_int_o = !instr_i[28];
          func = {dbl, 1'b0, rs2[1:0], 1'b0, src_int_o, dst_int_o};
          if (rs2 > 3) legal_o = 1'b0;
        end
        5'h1c, 5'h1e: begin
          unit_sel = Cvt;
          use_rm = 1'b0;
          uses_b_o = 1'b0;
          src_int_o = instr_i[28];
          dst_int_o = !instr_i[28];
          func = {dbl, 1'b1, f3[0], 2'b00, src_int_o, dst_int_o};
          move_word = dst_int_o && !dbl && f3 == 0;
          if (rs2 != 0 || f3 > 1 || (src_int_o && f3 != 0)) legal_o = 1'b0;
        end
        default: legal_o = 1'b0;
      endcase
    end
    if (use_rm && rm > 4) legal_o = 1'b0;
    if (!use_rm) rm = f3;
  end

  assign done_now = (|pending_q) && ((pending_q & ~done) == 8'd0);
  assign busy_o = (|pending_q) || done_hold_q;
  assign valid = pending_q & ~sent_q;
  assign done_o = done_hold_q || done_now;
  always_comb begin
    accrued = '0;
    for (int i = 0; i < 8; ++i)
      if (pending_q[i] && done[i]) accrued |= flags[i];
    flags_o = flags_q | accrued;
  end

  for (genvar i = 0; i < 8; ++i) begin : gen_lane
    logic [63:0] saved_q, lane_result;
    OpenBPU4Float lane (
      .clock(clk), .reset(!rst_n), .io_valid(valid[i]), .io_ready(ready[i]),
      .io_unit(unit_q), .io_func(func_q), .io_rm(rm_q),
      .io_a(a_q[i]), .io_b(b_q[i]), .io_c(c_q[i]),
      .io_done(done[i]), .io_result(result[i]), .io_flags(flags[i])
    );
    // FMV.X.W moves the raw low word even from a non-boxed register.
    assign lane_result = move_word_q ? {{32{a_q[i][31]}}, a_q[i][31:0]} : result[i];
    always_ff @(posedge clk) begin
      if (pending_q[i] && done[i]) saved_q <= lane_result;
    end
    assign result_o[i] = pending_q[i] ? lane_result : saved_q;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      sent_q <= '0;
      pending_q <= '0;
      flags_q <= '0;
      done_hold_q <= 1'b0;
    end else if (start_i) begin
      unit_q <= unit_sel;
      func_q <= func;
      rm_q <= rm;
      move_word_q <= move_word;
      a_q <= a_i;
      b_q <= b_i;
      c_q <= c_i;
      sent_q <= '0;
      pending_q <= mask_i;
      flags_q <= '0;
      done_hold_q <= 1'b0;
    end else begin
      sent_q <= sent_q | (valid & ready);
      pending_q <= pending_q & ~done;
      flags_q <= flags_o;
      // Latch completion if WBU stalls so single-pulse lane results remain valid.
      done_hold_q <= done_o && !accept_i;
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n) begin
    if (start_i) assert (!busy_o);
  end
  assert property (@(posedge clk) disable iff (!rst_n)
    done_o && !accept_i |=> done_o && busy_o && $stable(result_o) && $stable(flags_o));
`endif
endmodule
