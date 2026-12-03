module blackwell_wide_dot_front
  import blackwell_dot_pkg::*;
(
  input wide_req_t req,
  output wide_products_t d0,
  input wide_products_t q0,
  output wide_shifts_t d1
);
  accum_t c;
  // Below every finite wide product exponent (minimum -252).
  localparam logic signed [8:0] EMPTY_EXP = 9'sh100;
  logic [15:0][8:0] exps;
  logic [15:0] eligible;
  logic [2:0] classes;
  logic [3:0] group_emax_vld;
  logic global_emax_vld;
  always_comb begin
    c = accum_decode(req.c, req.shift);
    d0.c = {c.sign, c.sig, c.cls == FINITE ? c.e : EMPTY_EXP};
    classes = flags(c.cls, c.sign);
    for (int k = 0; k < 16; k++) begin
      d0.prod[k].sign = req.a[k].sign ^ req.b[k].sign;
      d0.prod[k].sig = req.a[k].sig * req.b[k].sig;
      d0.prod[k].e = 9'($signed(req.a[k].e)) + 9'($signed(req.b[k].e));
      eligible[k] = req.a[k].cls == FINITE && req.b[k].cls == FINITE;
      exps[k] = d0.prod[k].e;
      classes |= product_flags(req.a[k].cls, req.b[k].cls, d0.prod[k].sign);
    end
    d0.special = special_code(classes);
  end
  for (genvar g = 0; g < 4; g++) begin : g_group_max
    blackwell_dot_emax_tree #(
      .TERM_N(4),
      .EXP_W(9),
      .DEFAULT_EXP(EMPTY_EXP)
    ) group_max (
      .term_vld_i(eligible[4*g+:4]),
      .term_exp_flat_i(exps[4*g+:4]),
      .emax_o(d0.group_max[g]),
      .emax_vld_o(group_emax_vld[g])
    );
  end

  logic signed [8:0] global_emax;
  blackwell_dot_emax_tree #(
    .TERM_N(5),
    .EXP_W (9)
  ) global_max (
    .term_vld_i('1),
    .term_exp_flat_i({q0.c.e, q0.group_max}),
    .emax_o(global_emax),
    .emax_vld_o(global_emax_vld)
  );

  assign d1.emax = global_emax;
  assign d1.special = q0.special;
  assign d1.c_sign = q0.c.sign;
  assign d1.c_sig = q0.c.sig;
  assign d1.c_shift = alignment_shift(10'(global_emax), 10'($signed(q0.c.e)));
  for (genvar k = 0; k < 16; k++) begin : g_shift
    assign d1.prod_sign[k] = q0.prod[k].sign;
    assign d1.prod_sig[k] = q0.prod[k].sig;
    assign d1.prod_shift[k] = alignment_shift(10'(global_emax), 10'($signed(q0.prod[k].e)));
  end

  logic _unused_ok;
  assign _unused_ok = &{1'b0, group_emax_vld, global_emax_vld};
endmodule
