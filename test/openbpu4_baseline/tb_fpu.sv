// Check the writeback payload on every stalled cycle and on the accepting edge.
module tb_fpu #(parameter bit SHARE_PES = 1'b0);
  typedef logic [63:0] word_t;
  logic clk = 1'b0;
  always #5 clk = !clk;
  logic rst_n, start_i, accept_i;
  logic [31:0] instr_i;
  logic [2:0] frm_i, wid_i, wb_wid_o;
  logic [4:0] wb_rd_o;
  logic [7:0] wb_mask_o;
  logic ready_o, warp_busy_o, wb_fp_o;
  logic [31:0] x_busy_o, f_busy_o;
  logic [7:0] mask_i;
  logic [7:0][63:0] a_i, b_i, c_i, result_o, expected;
  logic legal_o, src_int_o, dst_int_o, uses_b_o, uses_c_o, busy_o, done_o;
  logic [4:0] flags_o;
  openbpu4_simt_fpu #(.SHARE_PES(SHARE_PES)) dut (.*);

  function automatic logic [31:0] op(input logic [4:0] fn, input logic dbl,
                                     input logic [4:0] rs2, input logic [2:0] rm = 0);
    return {fn, 1'b0, dbl, rs2, 5'd1, rm, 5'd4, 7'h53};
  endfunction

  function automatic logic [31:0] fused(input logic [6:0] opcode, input logic dbl);
    return {5'd3, 1'b0, dbl, 5'd2, 5'd1, 3'd0, 5'd4, opcode};
  endfunction

  task automatic lane(input int i, input word_t want, a, b = 0, c = 0);
    mask_i[i] = 1'b1;
    expected[i] = want;
    a_i[i] = a;
    b_i[i] = b;
    c_i[i] = c;
  endtask

  task automatic issue(input logic [31:0] insn, input logic [4:0] flags,
                       input logic [2:0] frm = 0);
    logic [7:0] active;
    active = mask_i;
    assert (ready_o && !busy_o && !done_o && |active);
    wid_i = 3'd5;
    instr_i = insn;
    frm_i = frm;
    start_i = 1'b1;
    @(posedge clk);
    assert (legal_o) else $fatal(1, "illegal instruction %h", insn);
    @(negedge clk);
    // A different warp can change every input immediately after issue.
    wid_i = 3'd1;
    start_i = 1'b0;
    mask_i = '0;
    instr_i = '0;
    frm_i = '0;
    a_i = '0;
    b_i = '0;
    c_i = '0;
    for (int cycles = 0; !done_o; cycles++) begin
      if (!busy_o || cycles >= 512) $fatal(1, "lost or stuck instruction %h", insn);
      @(negedge clk);
    end
    for (int stall = 3; stall >= 0; stall--) begin
      accept_i = stall == 0;
      @(posedge clk);
      assert (wb_wid_o == 5 && wb_mask_o == active && wb_rd_o == 4 && !warp_busy_o);
      assert (busy_o && done_o && flags_o === flags)
        else $fatal(1, "insn %h stall %0d busy=%b done=%b flags=%h expected=%h",
                    insn, stall, busy_o, done_o, flags_o, flags);
      for (int i = 0; i < 8; i++) if (active[i]) begin
        assert (result_o[i] === expected[i])
          else $fatal(1, "insn %h stall %0d lane %0d got=%h expected=%h",
                      insn, stall, i, result_o[i], expected[i]);
      end
      @(negedge clk);
    end
    accept_i = 1'b0;
    assert (!busy_o && !done_o) else $fatal(1, "did not retire %h", insn);
  endtask

  task automatic check_format(input logic dbl);
    word_t zero, one, two, three, max_finite, inf, neg_inf, qnan, sign;
    zero       = dbl ? 64'h0000_0000_0000_0000 : 64'hffff_ffff_0000_0000;
    one        = dbl ? 64'h3ff0_0000_0000_0000 : 64'hffff_ffff_3f80_0000;
    two        = dbl ? 64'h4000_0000_0000_0000 : 64'hffff_ffff_4000_0000;
    three      = dbl ? 64'h4008_0000_0000_0000 : 64'hffff_ffff_4040_0000;
    max_finite = dbl ? 64'h7fef_ffff_ffff_ffff : 64'hffff_ffff_7f7f_ffff;
    inf        = dbl ? 64'h7ff0_0000_0000_0000 : 64'hffff_ffff_7f80_0000;
    qnan       = dbl ? 64'h7ff8_0000_0000_0000 : 64'hffff_ffff_7fc0_0000;
    sign       = dbl ? 64'h8000_0000_0000_0000 : 64'h0000_0000_8000_0000;
    neg_inf    = inf | sign;

    lane(0, inf, max_finite, max_finite, one);
    lane(3, inf, max_finite, max_finite, zero);
    lane(7, inf, max_finite, max_finite, max_finite | sign);
    issue(fused(7'h43, dbl), 5'h05); // FMADD overflow and inexact
    lane(7, qnan, qnan, inf, neg_inf);
    issue(fused(7'h43, dbl), 0);
    lane(0, qnan, inf, zero, qnan);
    lane(7, qnan, inf, one, neg_inf);
    issue(fused(7'h43, dbl), 5'h10);
    lane(4, one, one, two, one);
    issue(fused(7'h47, dbl), 0); // FMSUB
    lane(4, one | sign, one, two, one);
    issue(fused(7'h4b, dbl), 0); // FNMSUB
    lane(4, three | sign, one, two, one);
    issue(fused(7'h4f, dbl), 0); // FNMADD

    // RV64 sign-extends both signed and unsigned word results.
    lane(1, 64'hffff_ffff_8000_0000, dbl ? 64'h41e0_0000_0000_0000 : 64'hffff_ffff_4f00_0000);
    issue(op(5'h18, dbl, 1), 0); // FCVT.WU of 2^31
    lane(0, '1, inf);
    issue(op(5'h18, dbl, 1), 5'h10); // FCVT.WU of infinity
    lane(7, '1, dbl ? 64'h41f0_0000_0000_0000 : 64'hffff_ffff_4f80_0000);
    issue(op(5'h18, dbl, 1), 5'h10); // FCVT.WU of 2^32
    lane(3, 64'hffff_ffff_8000_0000, neg_inf);
    issue(op(5'h18, dbl, 0), 5'h10); // FCVT.W
    lane(6, zero, 64'h0000_0001_0000_0000);
    issue(op(5'h1a, dbl, 0), 0); // FCVT from W
    lane(6, zero, 64'h0000_0001_0000_0000);
    issue(op(5'h1a, dbl, 1), 0); // FCVT from WU

    // Dynamic RTZ rounds 1.5 to 1 even after frm_i returns to RNE.
    lane(0, 64'd1, dbl ? 64'h3ff8_0000_0000_0000 : 64'hffff_ffff_3fc0_0000);
    issue(op(5'h18, dbl, 0, 7), 5'h01, 3'd1);
    lane(2, (qnan | sign | 64'd1), qnan | 64'd1, neg_inf);
    issue(op(5'h04, dbl, 2), 0); // FSGNJ preserves the NaN payload

    // Masked 0/0 lanes must not add invalid to divide-by-zero and inexact.
    a_i = {8{zero}};
    b_i = {8{zero}};
    lane(0, inf, one, zero);
    lane(3, dbl ? 64'h3fd5_5555_5555_5555 : 64'hffff_ffff_3eaa_aaab, one, three);
    lane(7, one, two, two);
    issue(op(5'h03, dbl, 2), 5'h09);
    lane(1, two, dbl ? 64'h4010_0000_0000_0000 : 64'hffff_ffff_4080_0000);
    issue(op(5'h0b, dbl, 0), 0); // FSQRT
    lane(7, two, dbl ? 64'h4010_0000_0000_0000 : 64'hffff_ffff_4080_0000);
    issue(op(5'h0b, dbl, 0, 3), 0); // Exact squares must not round up.
  endtask

  initial begin
    rst_n = 1'b0;
    wid_i = '0;
    start_i = 1'b0;
    accept_i = 1'b0;
    mask_i = '0;
    instr_i = '0;
    frm_i = '0;
    a_i = '0;
    b_i = '0;
    c_i = '0;
    repeat (3) @(negedge clk);
    rst_n = 1'b1;
    check_format(1'b0);
    check_format(1'b1);

    // The same malformed box is canonicalized by FADD and read raw by FMV.X.W.
    lane(5, 64'hffff_ffff_7fc0_0000, 64'h0000_0000_bf80_0000, 64'hffff_ffff_3f80_0000);
    issue(op(5'h00, 0, 2), 0);
    lane(5, 64'hffff_ffff_bf80_0000, 64'h0000_0000_bf80_0000);
    issue(op(5'h1c, 0, 0), 0);
    $display("PASS tb_fpu");
    $finish;
  end
endmodule
