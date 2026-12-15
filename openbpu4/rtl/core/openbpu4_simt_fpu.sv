// Track each transaction from issue through architectural writeback. The live
// destination records double as the scoreboard for the warp in decode.
module openbpu4_simt_fpu #(
  parameter int unsigned TAG_BITS = 3,
  parameter bit SHARE_PES = 1'b0,
  parameter bit ATTENTION_ONLY = 1'b0
) (
  input  logic clk, rst_n, start_i, accept_i,
  input  logic [31:0] instr_i,
  input  logic [2:0] wid_i, frm_i,
  input  logic [7:0] mask_i,
  input  logic [7:0][63:0] a_i, b_i, c_i,
  output logic legal_o, src_int_o, dst_int_o, uses_b_o, uses_c_o,
  output logic ready_o, busy_o, done_o,
  output logic warp_busy_o,
  output logic [31:0] x_busy_o, f_busy_o,
  output logic [2:0] wb_wid_o,
  output logic [4:0] wb_rd_o,
  output logic [7:0] wb_mask_o,
  output logic wb_fp_o,
  output logic [7:0][63:0] result_o,
  output logic [4:0] flags_o
);
  import VX_gpu_pkg::*;

  typedef struct packed {
    logic [2:0] wid;
    logic [4:0] rd;
    logic [7:0] mask;
    logic fp, accrue;
  } record_t;
  localparam int unsigned Slots = 1 << TAG_BITS;
  record_t [Slots-1:0] records_q;
  record_t wb;
  logic [Slots-1:0] live_q;
  logic [TAG_BITS-1:0] alloc_tag, req_tag_q, rsp_tag;
  logic req_valid_q;
  logic [INST_FPU_BITS-1:0] op, op_q;
  logic [INST_FMT_BITS-1:0] fmt, fmt_q;
  logic [INST_FRM_BITS-1:0] rm, rm_q;
  logic [7:0] mask_q;
  logic [7:0][63:0] a_q, b_q, c_q;
  logic [4:0] vx_flags;
  logic use_rm, check_a, ready, has_flags;
  // The paired profile accepts only single-precision operands and results.
  // Tie the format at the source. Keep fmt[1] for fused signs and RV64
  // integer conversions. Preserve raw FMV.W.X payloads.
  wire dbl = !ATTENTION_ONLY && instr_i[25];
  wire [2:0] f3 = instr_i[14:12];
  wire [4:0] rs2 = instr_i[24:20];

  // The SIMT core checks the major opcode and suppresses empty-mask starts.
  always_comb begin
    legal_o = !instr_i[26] && !(ATTENTION_ONLY && instr_i[25]);
    src_int_o = 1'b0;
    dst_int_o = 1'b0;
    uses_b_o = 1'b1;
    uses_c_o = instr_i[6:0] != 7'h53;
    check_a = !dbl;
    op = INST_FPU_ADD;
    fmt = {1'b0, dbl};
    rm = f3 == 3'd7 ? frm_i : f3;
    use_rm = 1'b1;
    if (uses_c_o) begin
      // NMADD negates both terms. fmt[1] toggles the addend's sign again.
      op = instr_i[3] ? INST_FPU_NMADD : INST_FPU_MADD;
      fmt[1] = instr_i[3] ^ instr_i[2];
    end else begin
      case (instr_i[31:27])
        5'h00, 5'h01: fmt[1] = instr_i[27];
        5'h02: op = INST_FPU_MUL;
        5'h03: op = INST_FPU_DIV;
        5'h0b: begin
          op = INST_FPU_SQRT;
          uses_b_o = 1'b0;
          if (rs2 != 5'd0) legal_o = 1'b0;
        end
        5'h04: begin
          op = INST_FPU_MISC;
          use_rm = 1'b0;
          rm = f3;
          if (f3 > 3'd2) legal_o = 1'b0;
        end
        5'h05: begin
          op = INST_FPU_MISC;
          use_rm = 1'b0;
          rm = {2'b11, f3[0]};
          if (f3 > 3'd1) legal_o = 1'b0;
        end
        5'h08: begin
          op = INST_FPU_F2F;
          uses_b_o = 1'b0;
          check_a = dbl; // FCVT.D.S reads a single, FCVT.S.D reads a double.
          if (ATTENTION_ONLY || rs2 != {4'b0, ~dbl}) legal_o = 1'b0;
        end
        5'h14: begin
          op = INST_FPU_CMP;
          use_rm = 1'b0;
          rm = f3;
          dst_int_o = 1'b1;
          if (f3 > 3'd2) legal_o = 1'b0;
        end
        5'h18, 5'h1a: begin
          uses_b_o = 1'b0;
          src_int_o = instr_i[28];
          dst_int_o = !instr_i[28];
          fmt[1] = rs2[1];
          if (src_int_o) begin
            op = rs2[0] ? INST_FPU_U2F : INST_FPU_I2F;
            check_a = 1'b0;
          end else begin
            op = rs2[0] ? INST_FPU_F2U : INST_FPU_F2I;
          end
          if (rs2 > 5'd3) legal_o = 1'b0;
        end
        5'h1c, 5'h1e: begin
          op = INST_FPU_MISC;
          use_rm = 1'b0;
          uses_b_o = 1'b0;
          src_int_o = instr_i[28];
          dst_int_o = !instr_i[28];
          rm = src_int_o ? 3'd5 : (f3[0] ? 3'd3 : 3'd4);
          // Both moves transfer raw bits. Only FCLASS.S checks the box.
          check_a = !dbl && dst_int_o && f3[0];
          if (rs2 != 5'd0 || f3 > 3'd1 || (src_int_o && f3 != 3'd0)) legal_o = 1'b0;
        end
        default: legal_o = 1'b0;
      endcase
    end
    if (use_rm && rm > 3'd4) legal_o = 1'b0;
  end

  function automatic logic [63:0] operand(input logic [63:0] data, input logic check_box);
    return (check_box && !(&data[63:32])) ? 64'hffff_ffff_7fc0_0000 : data;
  endfunction

  // Only pre-edge free tags are allocatable. A blocked response retains its
  // record, even for x0 (the flags and FS update are still outstanding).
  assign busy_o = |live_q;
  assign ready_o = !(&live_q) && (!req_valid_q || ready);
  always_comb begin
    alloc_tag = '0;
    warp_busy_o = 1'b0;
    x_busy_o = '0;
    f_busy_o = '0;
    for (int i = Slots-1; i >= 0; --i) begin
      if (!live_q[i]) alloc_tag = TAG_BITS'(i);
      if (live_q[i] && records_q[i].wid == wid_i) begin
        warp_busy_o = 1'b1;
        if (records_q[i].fp) f_busy_o[records_q[i].rd] = 1'b1;
        else if (records_q[i].rd != 0) x_busy_o[records_q[i].rd] = 1'b1;
      end
    end
  end

  // Each serializer retains the request through its final batch. The
  // Vortex response arbiter's two-entry buffer registers both data and
  // ready, so WBU backpressure cannot feed combinationally into issue.
  VX_fpu_std #(
    .NUM_LANES(8), .TAG_WIDTH(TAG_BITS), .OUT_BUF(3), .SHARE_PES(SHARE_PES)
  ) fpu (
    .clk(clk), .reset(!rst_n),
    .valid_in(req_valid_q), .ready_in(ready),
    .mask_in(mask_q), .tag_in(req_tag_q), .op_type(op_q), .fmt(fmt_q), .frm(rm_q),
    .dataa(a_q), .datab(b_q), .datac(c_q),
    .result(result_o), .has_fflags(has_flags), .fflags(vx_flags), .tag_out(rsp_tag),
    .ready_out(accept_i), .valid_out(done_o)
  );

  assign wb = records_q[rsp_tag];
  assign wb_wid_o = wb.wid;
  assign wb_rd_o = wb.rd;
  assign wb_mask_o = wb.mask;
  assign wb_fp_o = wb.fp;
  assign flags_o = wb.accrue && has_flags ? vx_flags : 5'd0;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      live_q <= '0;
      req_valid_q <= 1'b0;
    end else begin
      if (done_o && accept_i) live_q[rsp_tag] <= 1'b0;
      if (ready) req_valid_q <= 1'b0;
      if (start_i) begin
        live_q[alloc_tag] <= 1'b1;
        records_q[alloc_tag] <= {wid_i, instr_i[11:7], mask_i, !dst_int_o,
                                 op != INST_FPU_MISC || rm >= 3'd6};
        req_valid_q <= 1'b1;
        req_tag_q <= alloc_tag;
        op_q <= op;
        fmt_q <= fmt;
        rm_q <= rm;
        mask_q <= mask_i;
        for (int i = 0; i < 8; ++i) begin
          a_q[i] <= operand(a_i[i], check_a);
          b_q[i] <= operand(b_i[i], !dbl);
          c_q[i] <= operand(c_i[i], !dbl);
        end
      end
    end
  end

`ifndef SYNTHESIS
  initial assert (TAG_BITS >= 1 && TAG_BITS <= 4);
  always_ff @(posedge clk) if (rst_n) begin
    if (ATTENTION_ONLY && start_i)
      assert (!instr_i[25] && !fmt[0] && op != INST_FPU_F2F);
    if (start_i) assert (ready_o && legal_o && |mask_i && !live_q[alloc_tag]);
    if (req_valid_q) assert (live_q[req_tag_q]);
    if (done_o) begin
      assert (live_q[rsp_tag] && |wb.mask);
      if (start_i) assert (alloc_tag != rsp_tag);
    end
  end
  assert property (@(posedge clk) disable iff (!rst_n)
    req_valid_q && !ready |=> req_valid_q &&
      $stable({op_q, fmt_q, rm_q, req_tag_q, mask_q, a_q, b_q, c_q}));
  assert property (@(posedge clk) disable iff (!rst_n)
    done_o && !accept_i |=> done_o && $stable({rsp_tag, wb, result_o, flags_o}));
`endif
endmodule
