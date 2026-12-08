// Round-robin warp scheduling with synchronous fetch and in-order issue per
// warp. A busy functional unit blocks only its owner and competing users.
module openbpu4_simt_core import openbpu4_pkg::*; #(
  parameter int unsigned HART_ID = 0
) (
  input logic clk,
  input logic rst_n,
  input logic [63:0] ddr_bytes_i,
  output logic [7:0] req_valid,
  input logic [7:0] req_ready,
  output custom2_req_t [7:0] req,
  input logic [7:0] rsp_valid,
  output logic [7:0] rsp_ready,
  input custom2_sync_rsp_t [7:0] rsp,
  input logic [7:0] warp_waiting_i,
  input logic [7:0] warp_woke_i,
  output logic lsu_smem_store_inflight_o,
  output logic lsu_gmem_store_inflight_o,
  output logic cta_close_req_o,
  input logic cta_close_ack_i,
  output logic lsu_smem_req_valid,
  input logic lsu_smem_req_ready,
  output lsu_smem_req_t lsu_smem_req,
  input logic lsu_smem_rsp_valid,
  output logic lsu_smem_rsp_ready,
  input lsu_smem_rsp_t lsu_smem_rsp,
  input logic win_freg_wr_valid,
  output logic win_freg_wr_ready,
  input win_freg_wr_t win_freg_wr,
  input logic win_freg_rd_req_valid,
  input win_freg_rd_req_t win_freg_rd_req,
  output logic [255:0] win_freg_rd_rsp_data,
  input logic async_ireg_wr_valid,
  output logic async_ireg_wr_ready,
  input async_ireg_wr_t async_ireg_wr,
  input logic [7:0][15:0] win_freg_busy_i,
  input logic [7:0][31:1] win_ireg_busy_i,
  output logic lsu_gmem_req_valid,
  input logic lsu_gmem_req_ready,
  output lsu_gmem_req_t lsu_gmem_req,
  input logic lsu_gmem_rsp_valid,
  output logic lsu_gmem_rsp_ready,
  input lsu_gmem_rsp_t lsu_gmem_rsp,
  output logic [12:0] fetch_o,
  input logic [31:0] instr_i,
  output logic idle_o,
  output logic [3:0] error_o,
  output logic [63:0] bad_addr_o,
  input logic pause_i,
  output logic amo_issue_o,
  output logic amo_global_o,
  output logic [2:0] amo_wid_o,
  output logic [4:0] amo_fn_o,
  output lsu_gmem_req_t amo_op_o,
  input logic amo_done_i,
  input logic [7:0][63:0] amo_result_i,
  output logic lsu_idle_o
);
  typedef logic [7:0][63:0] lanes_t;
  typedef struct packed {
    logic [2:0] wid;
    logic [4:0] rd;
    logic [7:0] mask;
    logic fp;
  } destination_t;
  lanes_t x_q [0:255], f_q [0:255];
  logic [7:0][63:0] pc_q;
  logic [7:0][7:0] mask_q, fcsr_q;
  logic [7:0][1:0] fs_q;
  logic [7:0] active_q, pending_q, woke_q, answered_q;
  custom2_sync_rsp_t [7:0] saved_q, answer;
  logic [7:0] retire;
  logic [2:0] rr_q, wid, chosen, first;
  logic cta_q, closing_q, exec_q, available, done_pc, bad_pc;
  logic [7:0] eligible, mask;
  logic [63:0] pc, next_pc, target;
  logic [63:0] cycles_q;
  logic [7:0][63:0] retired_q;
  logic [7:0] smem_blocked, gmem_blocked;
  destination_t fp_dst_q, div_dst_q, amo_dst_q, sm_dst, gm_dst;
  lanes_t a, b, fa, fb, fc, alu, result, fp_result, div_result, sm_data, gm_data;
  logic [7:0][31:0] words;
  logic [7:0] take;
  logic fp_legal, src_int, dst_int, use_b, use_c, fp_busy, fp_done, fp_start;
  logic div_start, div_done, div_busy;
  logic [4:0] flags;
  logic [6:0] opcode, funct7;
  logic [4:0] rs1, rs2, rs3, rd;
  logic [2:0] fn;
  logic [11:0] csr;
  logic [63:0] csr_in, csr_old, csr_new;
  logic csr_known, csr_write, csr_ro;
  logic legal, hazard, issue, writes_x, reads_a, reads_b, reads_fa, reads_fb, writes_f;
  logic mem, mem_fp, atomic, is_fp, is_div, is_cmd, start_warp, end_warp, is_csr;
  logic sm_ready, gm_ready, global_addr, mem_issue;
  logic [3:0] mem_error;
  logic [63:0] bad_addr;
  logic [31:0] x_busy, f_busy;
  lsu_gmem_req_t op, sm_req;
  custom2_req_t command;
  wire [31:0] insn = instr_i;
  assign opcode = insn[6:0];
  assign funct7 = insn[31:25];
  assign fn = insn[14:12];
  assign rs1 = insn[19:15];
  assign rs2 = insn[24:20];
  assign rs3 = insn[31:27];
  assign rd = insn[11:7];
  assign csr = insn[31:20];
  assign pc = pc_q[wid];
  assign mask = mask_q[wid];
  assign a = rs1 == 0 ? '0 : x_q[{wid, rs1}];
  assign b = rs2 == 0 ? '0 : x_q[{wid, rs2}];
  assign fa = f_q[{wid, rs1}];
  assign fb = f_q[{wid, rs2}];
  assign fc = f_q[{wid, rs3}];
  assign x_busy = {win_ireg_busy_i[wid], 1'b0};
  assign f_busy = {16'b0, win_freg_busy_i[wid]};
  assign cta_close_req_o = closing_q;
  assign done_pc = !cta_q && pc == DonePc;
  assign bad_pc = pc < IramBase || {1'b0, pc} + 65'd4 > {1'b0, IramBase} + 65'h8000 ||
                  pc[1:0] != 0;
  assign lsu_idle_o = !(|smem_blocked) && !(|gmem_blocked);

  always_comb begin
    eligible = active_q & ~(pending_q | warp_waiting_i | smem_blocked | gmem_blocked);
    if (fp_busy) eligible[fp_dst_q.wid] = 1'b0;
    if (div_busy) eligible[div_dst_q.wid] = 1'b0;
    chosen = rr_q;
    first = 0;
    for (int i = 7; i >= 0; --i) begin
      if (eligible[rr_q + i[2:0]]) chosen = rr_q + i[2:0];
      if (mask[i]) first = i[2:0];
    end
    available = |eligible && !closing_q && !idle_o && !pause_i;
    fetch_o = exec_q ? pc_q[wid][14:2] : pc_q[chosen][14:2];
  end
  for (genvar i = 0; i < 8; ++i) begin : gen_alu
    assign words[i] = a[i][31:0];
    openbpu4_int_lane #(.LANE(i)) lane (
      .instr_i, .a_i(a[i]), .b_i(b[i]), .words_i(words), .mask_i(mask),
      .result_o(alu[i]), .take_o(take[i])
    );
  end
  openbpu4_divider divider (
    .clk, .rst_n, .start_i(div_start), .word_i(opcode[3]), .signed_i(!fn[0]),
    .rem_i(fn[1]), .a_i(a), .b_i(b), .busy_o(div_busy), .done_o(div_done),
    .result_o(div_result)
  );
  openbpu4_simt_fpu fpu (
    .clk, .rst_n, .start_i(fp_start), .instr_i, .frm_i(fcsr_q[wid][7:5]),
    .mask_i(mask), .a_i(src_int ? a : fa), .b_i(fb), .c_i(fc),
    .legal_o(fp_legal), .src_int_o(src_int), .dst_int_o(dst_int),
    .uses_b_o(use_b), .uses_c_o(use_c), .busy_o(fp_busy), .done_o(fp_done),
    .result_o(fp_result), .flags_o(flags)
  );

  // Every memory instruction is validated as a vector before issue. Store
  // acceptance and data return are tracked separately for the two apertures.
  assign mem_fp = opcode == 7'h07 || opcode == 7'h27;
  assign atomic = opcode == 7'h2f;
  assign mem = opcode == 7'h03 || opcode == 7'h23 || mem_fp || atomic;
  openbpu4_lsu_decode decode_addr (
    .instr_i, .mask_i(mask), .base_i(a), .data_i(mem_fp ? fb : b), .ddr_bytes_i,
    .mem_o(op), .global_o(global_addr), .error_o(mem_error), .bad_addr_o(bad_addr)
  );
  assign amo_issue_o = issue && (atomic || opcode == 7'h0f) && |mask;
  assign amo_global_o = global_addr || opcode == 7'h0f;
  assign amo_op_o = op;
  assign amo_wid_o = wid;
  // All-ones is reserved here for the standard RISC-V FENCE instruction.
  assign amo_fn_o = atomic ? insn[31:27] : 5'h1f;
  assign mem_issue = issue && mem && !atomic && |mask;
  openbpu4_lsu_port smem_port (
    .clk, .rst_n, .issue_i(mem_issue && !global_addr), .ready_o(sm_ready),
    .wid_i(wid), .rd_i(rd), .funct3_i(fn), .fp_i(mem_fp), .op_i(op),
    .req_valid(lsu_smem_req_valid), .req_ready(lsu_smem_req_ready), .req(sm_req),
    .rsp_valid(lsu_smem_rsp_valid), .rsp_ready(lsu_smem_rsp_ready), .rsp(lsu_smem_rsp),
    .blocked_o(smem_blocked), .store_inflight_o(lsu_smem_store_inflight_o),
    .wid_o(sm_dst.wid), .rd_o(sm_dst.rd), .fp_o(sm_dst.fp),
    .mask_o(sm_dst.mask), .result_o(sm_data)
  );
  assign lsu_smem_req.is_write = sm_req.is_write;
  assign lsu_smem_req.lane_mask = sm_req.lane_mask;
  assign lsu_smem_req.size = sm_req.size;
  assign lsu_smem_req.wdata = sm_req.wdata;
  for (genvar i = 0; i < 8; ++i) begin : gen_offset
    assign lsu_smem_req.addr[i] = sm_req.addr[i][15:0];
  end
  openbpu4_lsu_port gmem_port (
    .clk, .rst_n, .issue_i(mem_issue && global_addr), .ready_o(gm_ready),
    .wid_i(wid), .rd_i(rd), .funct3_i(fn), .fp_i(mem_fp), .op_i(op),
    .req_valid(lsu_gmem_req_valid), .req_ready(lsu_gmem_req_ready), .req(lsu_gmem_req),
    .rsp_valid(lsu_gmem_rsp_valid), .rsp_ready(lsu_gmem_rsp_ready), .rsp(lsu_gmem_rsp),
    .blocked_o(gmem_blocked), .store_inflight_o(lsu_gmem_store_inflight_o),
    .wid_o(gm_dst.wid), .rd_o(gm_dst.rd), .fp_o(gm_dst.fp),
    .mask_o(gm_dst.mask), .result_o(gm_data)
  );

  always_comb begin
    csr_known = 1'b1;
    csr_ro = 1'b0;
    case (csr)
      12'h001: csr_old = {59'b0, fcsr_q[wid][4:0]};
      12'h002: csr_old = {61'b0, fcsr_q[wid][7:5]};
      12'h003: csr_old = {56'b0, fcsr_q[wid]};
      12'h00a: csr_old = {56'b0, mask};
      12'h300: csr_old = {49'b0, fs_q[wid], 13'b0};
      12'h00e: begin csr_old = {58'b0, wid, 3'b0}; csr_ro = 1'b1; end
      12'hf14: begin csr_old = 64'(HART_ID); csr_ro = 1'b1; end
      12'hc00, 12'hc01: begin csr_old = cycles_q; csr_ro = 1'b1; end
      12'hc02: begin csr_old = retired_q[wid]; csr_ro = 1'b1; end
      default: begin csr_old = '0; csr_known = 1'b0; end
    endcase
    csr_write = fn[1:0] == 1 || rs1 != 0;
    csr_in = fn[2] ? {59'b0, rs1} : a[first];
    case (fn[1:0])
      2: csr_new = csr_old | csr_in;
      3: csr_new = csr_old & ~csr_in;
      default: csr_new = csr_in;
    endcase
  end

  assign is_cmd = opcode == 7'h5b && funct7 <= 1;
  assign start_warp = opcode == 7'h7b && csr == 12'h00c && fn == 0 && rd == 0;
  assign end_warp = insn == 32'h00e0007b;
  assign is_csr = opcode == 7'h73;
  assign is_fp = opcode inside {7'h43, 7'h47, 7'h4b, 7'h4f, 7'h53};
  assign is_div = opcode inside {7'h33, 7'h3b} && funct7 == 1 && fn[2];
  assign command = {insn[25], fn, rd, mask, a == {8{a[0]}}, b == {8{b[0]}}, a[0], b[0]};
  assign reads_a = is_fp ? src_int : (is_csr ? !fn[2] :
                   !(opcode inside {7'h37, 7'h17, 7'h6f, 7'h0f}));
  assign reads_b = opcode inside {7'h33, 7'h3b, 7'h5b, 7'h63, 7'h23, 7'h2f};
  assign reads_fa = is_fp && !src_int;
  assign reads_fb = (is_fp && use_b) || opcode == 7'h27;
  assign writes_x = is_fp ? dst_int : !(opcode inside {7'h63, 7'h23, 7'h27, 7'h07, 7'h7b, 7'h0f});
  assign writes_f = (is_fp && !dst_int) || opcode == 7'h07;
  always_comb begin
    hazard = (reads_a && x_busy[rs1]) || (reads_b && x_busy[rs2]) ||
             (writes_x && x_busy[rd]) || (reads_fa && f_busy[rs1]) ||
             (reads_fb && f_busy[rs2]) || (is_fp && use_c && f_busy[rs3]) ||
             (writes_f && f_busy[rd]);
    if (is_cmd && funct7 == 0 && fn >= 6 && |f_busy[15:0]) hazard = 1'b1;
    if (is_fp && fp_busy) hazard = 1'b1;
    if (is_div && div_busy) hazard = 1'b1;
    legal = 1'b1;
    next_pc = pc + 64'd4;
    target = next_pc;
    result = alu;
    case (opcode)
      7'h37: result = {8{{{32{insn[31]}}, insn[31:12], 12'b0}}};
      7'h17: result = {8{pc + {{32{insn[31]}}, insn[31:12], 12'b0}}};
      7'h6f: begin
        result = {8{next_pc}};
        target = pc + {{44{insn[31]}}, insn[19:12], insn[20], insn[30:21], 1'b0};
      end
      7'h67: begin
        legal = fn == 0;
        result = {8{next_pc}};
        target = (a[first] + {{52{insn[31]}}, csr}) & ~64'b1;
      end
      7'h63: begin
        legal = fn != 2 && fn != 3;
        if (take[first] && |mask)
          target = pc + {{52{insn[31]}}, insn[7], insn[30:25], insn[11:8], 1'b0};
      end
      7'h13: begin
        if (fn == 1) legal = insn[31:26] == 0;
        if (fn == 5) legal = insn[31:26] inside {6'h00, 6'h10};
      end
      7'h1b: legal = fn == 0 || (fn == 1 && funct7 == 0) ||
                     (fn == 5 && funct7 inside {7'h00, 7'h20});
      7'h33: legal = funct7 <= 1 || (funct7 == 7'h20 && (fn == 0 || fn == 5)) ||
                     (funct7 == 7'h60 && fn == 0 && rs1 == 0 && rs2 == 0);
      7'h3b: legal = (funct7 == 0 && fn inside {3'd0, 3'd1, 3'd5}) ||
                     (funct7 == 7'h20 && (fn == 0 || fn == 5)) ||
                     (funct7 == 1 && (fn == 0 || fn[2]));
      7'h03: legal = fn != 7;
      7'h23: legal = !fn[2];
      7'h07, 7'h27: legal = fn == 2 || fn == 3;
      7'h2f: legal = (fn == 2 || fn == 3) &&
                     (insn[31:27] inside {5'd0, 5'd1, 5'd2, 5'd3, 5'd4, 5'd8, 5'd12,
                                          5'd16, 5'd20, 5'd24, 5'd28}) &&
                     (insn[31:27] != 2 || rs2 == 0);
      7'h0f: legal = fn == 0 || fn == 1;
      7'h73: begin
        legal = fn[1:0] != 0 && csr_known && !(csr_ro && csr_write);
        result = {8{csr_old}};
      end
      7'h7b: legal = start_warp || end_warp;
      7'h5b: legal = is_cmd || (funct7 == 2 && !fn[2]);
      default: legal = is_fp && fp_legal;
    endcase
  end

  always_comb begin
    error_o = 0;
    bad_addr_o = pc;
    if (exec_q && !pause_i && !done_pc) begin
      if (bad_pc) error_o = 1;
      else if (!legal) error_o = 4;
      else if (!hazard && mem && mem_error != 0) begin
        error_o = mem_error;
        bad_addr_o = bad_addr;
      end
    end
  end

  wire offer = exec_q && !pause_i && !done_pc && !hazard && error_o == 0;
  assign issue = offer && (!is_cmd || req_ready[wid]) &&
                 (!mem || atomic || mask == 0 || (global_addr ? gm_ready : sm_ready));
  assign fp_start = issue && is_fp && |mask;
  assign div_start = issue && is_div && |mask;
  assign req_valid = offer && is_cmd ? (8'b1 << wid) : '0;
  assign req = {8{command}};
  assign rsp_ready = '1;
  assign async_ireg_wr_ready = 1'b1;
  assign win_freg_wr_ready = 1'b1;
  for (genvar w = 0; w < 8; ++w) begin : gen_retire
    assign answer[w] = rsp_valid[w] ? rsp[w] : saved_q[w];
    assign retire[w] = pending_q[w] && (answered_q[w] || rsp_valid[w]) &&
                       (!answer[w].park_warp || woke_q[w] || warp_woke_i[w]);
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      active_q <= 8'b1;
      pc_q <= {8{IramBase}};
      mask_q <= '1;
      fcsr_q <= '0;
      fs_q <= '0;
      cycles_q <= '0;
      retired_q <= '0;
      rr_q <= 0;
      wid <= 0;
      exec_q <= 1'b0;
      idle_o <= 1'b0;
      cta_q <= 1'b0;
      closing_q <= 1'b0;
      pending_q <= '0;
      answered_q <= '0;
      woke_q <= '0;
    end else begin
      cycles_q <= cycles_q + 1'b1;
      if (!exec_q && available) begin
        wid <= chosen;
        rr_q <= chosen + 1'b1;
        exec_q <= 1'b1;
      end else if (exec_q && !pause_i) begin
        // Skip a resource hazard and retry when this warp next wins the grant.
        // A presented command keeps the instruction and operands until fire.
        exec_q <= offer && is_cmd && !req_ready[wid];
        if (done_pc) idle_o <= 1'b1;
      end
      if (issue) begin
        pc_q[wid] <= target;
        if (!is_cmd) retired_q[wid] <= retired_q[wid] + 1'b1;
        if (fp_start) fp_dst_q <= {wid, rd, mask, !dst_int};
        if (div_start) div_dst_q <= {wid, rd, mask, 1'b0};
        if (amo_issue_o) amo_dst_q <= {wid, atomic ? rd : 5'b0, mask, 1'b0};
        if (is_csr && csr_write) begin
          case (csr)
            12'h001: fcsr_q[wid][4:0] <= csr_new[4:0];
            12'h002: fcsr_q[wid][7:5] <= csr_new[2:0];
            12'h003: fcsr_q[wid] <= csr_new[7:0];
            12'h00a: mask_q[wid] <= csr_new[7:0];
            12'h300: fs_q[wid] <= csr_new[14:13];
            default: ;
          endcase
          if (csr <= 3) fs_q[wid] <= 2'b11;
        end
        if (start_warp && !cta_q && command.rs1_uniform && a[0] <= 8) begin
          cta_q <= 1'b1;
          for (int w = 0; w < 8; ++w) begin
            active_q[w] <= w == 0 || 64'(w) < a[0];
            mask_q[w] <= '1;
            pc_q[w] <= next_pc;
          end
        end
        if (end_warp && cta_q) begin
          active_q[wid] <= 1'b0;
          if (active_q == (8'b1 << wid)) closing_q <= 1'b1;
        end
      end
      if (cta_close_ack_i) begin
        cta_q <= 1'b0;
        closing_q <= 1'b0;
        active_q <= 8'b1;
        rr_q <= 0;
      end
      if (fp_done) begin
        fcsr_q[fp_dst_q.wid][4:0] <= fcsr_q[fp_dst_q.wid][4:0] | flags;
        fs_q[fp_dst_q.wid] <= 2'b11;
      end
      if (sm_dst.fp && |sm_dst.mask) fs_q[sm_dst.wid] <= 2'b11;
      if (gm_dst.fp && |gm_dst.mask) fs_q[gm_dst.wid] <= 2'b11;
      if (win_freg_wr_valid && win_freg_wr.set_dirty_fs) fs_q[win_freg_wr.wid] <= 2'b11;
      for (int w = 0; w < 8; ++w) begin
        if (req_valid[w] && req_ready[w]) pending_q[w] <= 1'b1;
        if (rsp_valid[w]) begin
          saved_q[w] <= rsp[w];
          answered_q[w] <= 1'b1;
        end
        if (warp_woke_i[w]) woke_q[w] <= 1'b1;
        if (retire[w]) begin
          pending_q[w] <= 1'b0;
          answered_q[w] <= 1'b0;
          woke_q[w] <= 1'b0;
          retired_q[w] <= retired_q[w] + 1'b1;
        end
      end
    end
  end

  // Each warp has at most one synchronous issuer. Independent window ports
  // may write a different register on the same edge. Scoreboards exclude
  // aliasing until the edge following the asynchronous transfer.
  always_ff @(posedge clk) begin
    if (rst_n) begin
      for (int w = 0; w < 8; ++w) begin
        if (retire[w] && !answer[w].is_async_win && answer[w].rd != 0)
          x_q[{w[2:0], answer[w].rd}] <= {8{{32'b0, answer[w].status}}};
      end
      for (int i = 0; i < 8; ++i) begin
        if (issue && writes_x && !is_cmd && !is_fp && !is_div && !mem && rd != 0 && mask[i])
          x_q[{wid, rd}][i] <= result[i];
        if (div_done && div_dst_q.mask[i] && div_dst_q.rd != 0)
          x_q[{div_dst_q.wid, div_dst_q.rd}][i] <= div_result[i];
        if (amo_done_i && amo_dst_q.mask[i] && amo_dst_q.rd != 0)
          x_q[{amo_dst_q.wid, amo_dst_q.rd}][i] <= amo_result_i[i];
        if (fp_done && fp_dst_q.mask[i]) begin
          if (fp_dst_q.fp) f_q[{fp_dst_q.wid, fp_dst_q.rd}][i] <= fp_result[i];
          else if (fp_dst_q.rd != 0) x_q[{fp_dst_q.wid, fp_dst_q.rd}][i] <= fp_result[i];
        end
        if (sm_dst.mask[i]) begin
          if (sm_dst.fp) f_q[{sm_dst.wid, sm_dst.rd}][i] <= sm_data[i];
          else if (sm_dst.rd != 0) x_q[{sm_dst.wid, sm_dst.rd}][i] <= sm_data[i];
        end
        if (gm_dst.mask[i]) begin
          if (gm_dst.fp) f_q[{gm_dst.wid, gm_dst.rd}][i] <= gm_data[i];
          else if (gm_dst.rd != 0) x_q[{gm_dst.wid, gm_dst.rd}][i] <= gm_data[i];
        end
        if (async_ireg_wr_valid && async_ireg_wr.lane_mask[i] && async_ireg_wr.rd != 0)
          x_q[{async_ireg_wr.wid, async_ireg_wr.rd}][i] <= async_ireg_wr.data[64*i +: 64];
        if (win_freg_wr_valid && win_freg_wr.lane_mask[i])
          f_q[{win_freg_wr.wid, 1'b0, win_freg_wr.freg_idx}][i] <=
            {32'hffff_ffff, win_freg_wr.data32[32*i +: 32]};
        if (win_freg_rd_req_valid)
          win_freg_rd_rsp_data[32*i +: 32] <=
            f_q[{win_freg_rd_req.wid, 1'b0, win_freg_rd_req.freg_idx}][i][31:0];
      end
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n) begin
    if ($test$plusargs("trace") && HART_ID == 0 && issue)
      $display("issue %d warp=%0d pc=%h insn=%h mask=%h a=%h b=%h dst=%h",
               cycles_q, wid, pc, insn, mask, a[0], b[0], result[0]);
    assert ((rsp_valid & ~pending_q) == 0);
    assert ((warp_woke_i & ~pending_q) == 0);
    assert (!cta_close_ack_i || closing_q);
    assert (!(issue && pending_q[wid]));
    if (issue && csr == 12'hf14 && is_csr) assert (result[0] == 64'(HART_ID));
  end
`endif
endmodule
