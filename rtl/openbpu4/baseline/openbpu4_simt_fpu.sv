// One warp operation at a time. Requires Vortex STD with XLEN = FLEN = 64.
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
  import VX_gpu_pkg::*;

  typedef enum logic [1:0] {Idle, Send, WaitResult, Hold} state_t;
  state_t state_q;
  logic [INST_FPU_BITS-1:0] op, op_q;
  logic [INST_FMT_BITS-1:0] fmt, fmt_q;
  logic [INST_FRM_BITS-1:0] rm, rm_q;
  logic [7:0] mask_q;
  logic [7:0][63:0] a_q, b_q, c_q, result;
  logic [4:0] vx_flags, flags, flags_q;
  logic use_rm, check_a, ready, valid, has_flags;
  wire dbl = instr_i[25];
  wire [2:0] f3 = instr_i[14:12];
  wire [4:0] rs2 = instr_i[24:20];

  // The SIMT core checks the major opcode and suppresses empty-mask starts.
  always_comb begin
    legal_o = !instr_i[26];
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
          if (rs2 != {4'b0, ~dbl}) legal_o = 1'b0;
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

  // The serializer can hold ready low across several batches. Keep the
  // entire request stable until it has consumed the last batch.
  VX_fpu_std #(.NUM_LANES(8), .TAG_WIDTH(1)) fpu (
    .clk(clk), .reset(!rst_n),
    .valid_in(state_q == Send), .ready_in(ready),
    .mask_in(mask_q), .tag_in(1'b0), .op_type(op_q), .fmt(fmt_q), .frm(rm_q),
    .dataa(a_q), .datab(b_q), .datac(c_q),
    .result(result), .has_fflags(has_flags), .fflags(vx_flags), .tag_out(),
    .ready_out(1'b1), .valid_out(valid)
  );

  // Vortex has already reduced flags across active lanes. Sign injection,
  // classification and raw moves never update architectural fflags.
  assign flags = has_flags && (op_q != INST_FPU_MISC || rm_q >= 3'd6) ? vx_flags : 5'd0;

  assign busy_o = state_q != Idle;
  assign done_o = state_q == Hold || (state_q == WaitResult && valid);
  assign result_o = state_q == Hold ? a_q : result;
  assign flags_o = state_q == Hold ? flags_q : flags;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= Idle;
    end else begin
      case (state_q)
        Idle: if (start_i && |mask_i) begin
          state_q <= Send;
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
        Send: if (ready) state_q <= WaitResult;
        WaitResult: if (valid) begin
          // Always drain Vortex. The first operand register is free by now
          // and can hold a blocked response without a WBU-to-FPU ready path.
          if (accept_i) begin
            state_q <= Idle;
          end else begin
            a_q <= result;
            flags_q <= flags;
            state_q <= Hold;
          end
        end
        Hold: if (accept_i) state_q <= Idle;
        default: state_q <= Idle;
      endcase
    end
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n) begin
    if (start_i) assert (!busy_o);
    if (valid) assert (state_q == WaitResult);
  end
  assert property (@(posedge clk) disable iff (!rst_n)
    done_o && !accept_i |=> done_o && busy_o && $stable(result_o) && $stable(flags_o));
`endif
endmodule
