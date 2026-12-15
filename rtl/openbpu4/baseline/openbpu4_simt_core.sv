// Round-robin warp scheduling with synchronous fetch and in-order issue per
// warp. The FP tag store tracks independent destinations across all warps.
module openbpu4_simt_core import openbpu4_pkg::*; #(
  parameter int unsigned HART_ID = 0,
  parameter bit ENABLE_VEC = 1'b0,
  parameter bit ENABLE_FOLD = 1'b0,
  parameter bit ENABLE_IDX = 1'b0,
  parameter bit ATTENTION_ONLY = 1'b0,
  parameter bit SHARE_PES = 1'b0,
  // Only the isolated capacity sweep overrides the production eight slots.
  parameter int unsigned FP_TAG_BITS = 3
) (
  input logic clk,
  input logic rst_n, cancel_i,
  input logic [63:0] ddr_bytes_i,
  output logic [7:0] req_valid,
  input logic [7:0] req_ready,
  output custom2_req_t [7:0] req,
  input logic [7:0] rsp_valid,
  output logic [7:0] rsp_ready,
  input custom2_sync_rsp_t [7:0] rsp,
  input logic [7:0] warp_waiting_i,
  input logic [7:0] warp_woke_i,
  input logic [7:0] vec_owners,
  input logic vec_publish,
  input logic [2:0] vec_wid,
  input logic [4:0] vec_flags,
  output logic lsu_smem_store_inflight_o,
  output logic lsu_gmem_store_inflight_o,
  output logic cta_active_o,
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
  output logic fault_now_o,
  output logic [3:0] error_o,
  output logic [63:0] bad_addr_o,
  input logic pause_i,
  output logic fence_issue_o,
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
  logic [7:0][63:0] pc_q;
  logic [7:0][7:0] mask_q, fcsr_q;
  logic [7:0][1:0] fs_q;
  logic [7:0] active_q, pending_q, woke_q, answered_q;
  localparam int unsigned STATUS_W = ATTENTION_ONLY ? 2 : 32;
  typedef struct packed {
    logic [4:0] rd;
    logic is_async_win, park_warp;
    logic [STATUS_W-1:0] status;
  } reply_t;
  reply_t [7:0] saved_q, incoming, answer;
  logic [7:0] retire;
  logic [2:0] rr_q, wid, chosen, first;
  logic cta_q, closing_q, exec_q, cmd_hold_q, available, done_pc, bad_pc;
  logic [7:0] eligible, sm_resume, mask;
  logic [63:0] pc, next_pc, target;
  logic [63:0] cycles_q;
  logic [7:0][63:0] retired_q;
  logic [7:0] smem_blocked, gmem_blocked;
  destination_t fp_dst_q, div_dst_q, amo_dst_q, sm_dst, gm_dst;
  lanes_t a, b, fa, fb, fc, alu, result, fp_result, div_result, sm_data, gm_data;
  logic [7:0][31:0] words;
  logic [7:0] take;
  logic fp_legal, src_int, dst_int, use_b, use_c, fp_busy, fp_done, fp_start, fp_accept;
  logic fp_ready, fp_warp_busy, fp_csr, retry_x_q;
  logic [31:0] fp_x_busy, fp_f_busy;
  logic [7:0] fp_wait_q;
  logic [2:0] fp_turn_q, fp_next;
  logic fp_denied;
  logic [7:0] retire_x_grant;
  logic div_start, div_done, div_busy, div_accept;
  logic is_mul, mul_start, mul_valid_q, mul_grant;
  destination_t mul_dst_q;
  lanes_t mul_result;
  logic sm_wb_valid, sm_wb_ready, gm_wb_valid, gm_wb_ready;
  logic [4:0] flags;
  logic [6:0] opcode, funct7;
  logic [4:0] rs1, rs2, rs3, rd;
  logic [2:0] fn;
  logic [11:0] csr;
  logic [63:0] csr_in, csr_old, csr_new;
  logic csr_known, csr_write, csr_ro;
  logic legal, hazard, issue, writes_x, writes_x_1cyc, wb_stall;
  logic reads_a, reads_b, reads_fa, reads_fb, writes_f;
  logic mem, mem_fp, atomic, is_fp, is_div, is_cmd, start_warp, end_warp, is_csr;
  logic sm_ready, gm_ready, global_addr, mem_issue, mem_grant, offer;
  localparam int unsigned LSU_WARPS = ATTENTION_ONLY ? 4 : 8;
  typedef logic [LSU_WARPS-1:0] contenders_t;
  contenders_t sm_wait_q, gm_wait_q, sm_turn, gm_turn, contender;
  logic [3:0] mem_error;
  logic [63:0] bad_addr;
  logic [31:0] x_busy, f_busy;
  lsu_gmem_req_t op, sm_req;
  custom2_req_t command, cmd_req_q;
  logic [7:0] retire_ready, retire_x_req;
  logic [2:0] retire_win_w;
  logic amo_req, async_req, sm_x_req, gm_x_req, div_x_req, fp_x_req, retire_x_any;
  logic fp_f_req, sm_f_req, gm_f_req, win_f_req;
  logic amo_x_grant, async_x_grant, sm_x_grant, gm_x_grant, div_x_grant, fp_x_grant;
  logic retire_x_grant_any;
  logic [5:0] x_requests;
  logic x_service;
  logic fp_f_grant, sm_f_grant, gm_f_grant, win_f_grant;
  logic x_wbu_valid, f_wbu_valid;
  logic x_we, f_we;
  logic [7:0] x_waddr, f_waddr, x_wmask, f_wmask;
  lanes_t x_wdata, f_wdata;
  // IRAM is immutable during a launch. Only its word index is needed to
  // validate a speculative return. Protection and reporting use the full PC.
  logic [31:0] insn;
  logic [12:0] return_pc_q, slot_pc_q;
  logic [2:0] return_wid_q;
  logic return_valid_q, slot_valid_q, slot_hit, hold_slot;
  logic [12:0] fetch_base;
  logic predict_slot, predict_return;
  logic [7:0] runnable;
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

  // The paired attention ABI admits up to four warp IDs. Keep external
  // transaction tags unchanged, and reject larger launches before activation.
  localparam int unsigned RF_W = ATTENTION_ONLY ? 7 : 8;
  localparam int unsigned F_W = ATTENTION_ONLY ? 32 : 64;
  typedef logic [RF_W-1:0] rf_addr_t;
  function automatic logic [63:0] boxed(input logic [F_W-1:0] value);
    return {{(64-F_W){1'b1}}, value};
  endfunction

  for (genvar l = 0; l < 8; ++l) begin : gen_rf
    (* ram_style = "distributed" *) logic [63:0] x_mem [0:(1<<RF_W)-1];
    (* ram_style = "distributed" *) logic [F_W-1:0] f_mem [0:(1<<RF_W)-1];
    logic [31:0] win_rd_q;

    assign a[l] = (rs1 == 5'd0) ? 64'd0 : x_mem[rf_addr_t'({wid, rs1})];
    assign b[l] = (rs2 == 5'd0) ? 64'd0 : x_mem[rf_addr_t'({wid, rs2})];
    assign fa[l] = boxed(f_mem[rf_addr_t'({wid, rs1})]);
    assign fb[l] = boxed(f_mem[rf_addr_t'({wid, rs2})]);
    assign fc[l] = boxed(f_mem[rf_addr_t'({wid, rs3})]);

    always_ff @(posedge clk) begin
      if (x_we && x_wmask[l] && (x_waddr[4:0] != 5'd0)) begin
        x_mem[rf_addr_t'(x_waddr)] <= x_wdata[l];
      end
    end

    always_ff @(posedge clk) begin
      if (f_we && f_wmask[l]) begin
        f_mem[rf_addr_t'(f_waddr)] <= f_wdata[l][F_W-1:0];
      end
    end

    always_ff @(posedge clk) begin
      if (!rst_n) begin
        win_rd_q <= 32'd0;
      end else if (win_freg_rd_req_valid) begin
        win_rd_q <= f_mem[rf_addr_t'({win_freg_rd_req.wid, 1'b0, win_freg_rd_req.freg_idx})][31:0];
      end
    end

    assign win_freg_rd_rsp_data[32*l +: 32] = win_rd_q;
  end
  assign x_busy = fp_x_busy | {win_ireg_busy_i[wid], 1'b0};
  assign f_busy = fp_f_busy | {16'b0, win_freg_busy_i[wid]};
  // The CTA remains active while its final END_WARP drains pending work.
  assign cta_active_o = cta_q;
  assign cta_close_req_o = closing_q;
  assign done_pc = !cta_q && pc == DonePc;
  assign bad_pc = pc < IramBase || {1'b0, pc} + 65'd4 > {1'b0, IramBase} + 65'h8000 ||
                  pc[1:0] != 0;
  assign lsu_idle_o = !(|smem_blocked) && !(|gmem_blocked);

  always_comb begin
    runnable = active_q & ~(pending_q | warp_waiting_i | gmem_blocked);
    if (div_busy) runnable[div_dst_q.wid] = 1'b0;
    eligible = runnable & ~smem_blocked;
    // Preserve rotating FP admission across short windows of capacity.
    if (SHARE_PES && |fp_wait_q) eligible &= ~fp_wait_q | (8'b1 << fp_next);
    // An idle fetch beat can look ahead for a blocked local load. Neither
    // the port's live ready nor any writeback grant drives the address.
    sm_resume = runnable & smem_blocked;
    chosen = (|sm_resume) ? sm_dst.wid : rr_q;
    first = 0;
    for (int i = 7; i >= 0; --i) begin
      if (eligible[rr_q + i[2:0]]) chosen = rr_q + i[2:0];
      if (mask[i]) first = i[2:0];
    end
    available = (|eligible || |sm_resume) && !closing_q && !idle_o && !pause_i;
  end

  // F selects a warp. R tags the synchronous return. X checks the tag
  // against the committed PC and live owners before decoding side effects.
  // Predict at most two sequential words, even with a single runnable warp.
  // A redirect or failed issue automatically resynchronizes at pc_q.
  assign slot_hit = slot_valid_q && slot_pc_q == pc[14:2];
  assign exec_q = slot_hit && runnable[wid] && !smem_blocked[wid] &&
                  !closing_q && !idle_o && !(mul_valid_q && mul_dst_q.wid == wid);
  assign fetch_base = pc_q[chosen][14:2];
  assign predict_slot = slot_hit && chosen == wid;
  assign predict_return = return_valid_q && chosen == return_wid_q &&
                          return_pc_q == fetch_base + 13'(predict_slot);
  // A shared FP instruction uses two batches. If its successor is
  // already returning for this warp, fetch that successor again. A
  // one-beat denial then retries immediately. A longer wait loses the
  // sequential match and falls back to repeated current-PC fetches.
  // Only registered instruction and PC tags affect this prediction.
  wire fp_duplicate = SHARE_PES && is_fp && predict_slot && predict_return;
  // A denied load or store still owns its PC. Retry it without relying
  // on the aperture's combinational response or a live writeback grant.
  wire [7:0] retry_pc = fp_wait_q | 8'(sm_wait_q) | 8'(gm_wait_q);
  assign fetch_o = fp_duplicate ? fetch_base + 13'd1 :
                   retry_pc[chosen] ? fetch_base : fetch_base + 13'(predict_slot) + 13'(predict_return);

  for (genvar i = 0; i < 8; ++i) begin : gen_alu
    assign words[i] = a[i][31:0];
    openbpu4_int_lane #(.LANE(i), .ENABLE_MUL(!ATTENTION_ONLY)) lane (
      .clk, .mul_start_i(mul_start), .mul_result_o(mul_result[i]),
      .instr_i(insn), .a_i(a[i]), .b_i(b[i]), .words_i(words), .mask_i(mask),
      .result_o(alu[i]), .take_o(take[i])
    );
  end
  if (ATTENTION_ONLY) begin : gen_no_div
    assign div_done = 1'b0;
    assign div_busy = 1'b0;
    assign div_result = '0;
  end else begin : gen_div
    openbpu4_divider divider (
      .clk, .rst_n, .start_i(div_start), .accept_i(div_accept),
      .word_i(opcode[3]), .signed_i(!fn[0]),
      .rem_i(fn[1]), .a_i(a), .b_i(b), .busy_o(div_busy), .done_o(div_done),
      .result_o(div_result)
    );
  end
  openbpu4_simt_fpu #(
    .TAG_BITS(FP_TAG_BITS), .SHARE_PES(SHARE_PES), .ATTENTION_ONLY(ATTENTION_ONLY)
  ) fpu (
    .clk, .rst_n, .start_i(fp_start), .accept_i(fp_accept),
    .instr_i(insn), .wid_i(wid), .frm_i(fcsr_q[wid][7:5]),
    .mask_i(mask), .a_i(src_int ? a : fa), .b_i(fb), .c_i(fc),
    .legal_o(fp_legal), .src_int_o(src_int), .dst_int_o(dst_int),
    .uses_b_o(use_b), .uses_c_o(use_c), .busy_o(fp_busy), .done_o(fp_done),
    .ready_o(fp_ready), .warp_busy_o(fp_warp_busy),
    .x_busy_o(fp_x_busy), .f_busy_o(fp_f_busy),
    .wb_wid_o(fp_dst_q.wid), .wb_rd_o(fp_dst_q.rd),
    .wb_mask_o(fp_dst_q.mask), .wb_fp_o(fp_dst_q.fp),
    .result_o(fp_result), .flags_o(flags)
  );

  // Scheduling visits alone do not guarantee access to an intermittently
  // free tag. Remember only operand-ready contenders. They retain their PC
  // and cannot acquire a new dependency before this instruction issues.
  always_comb begin
    fp_next = fp_turn_q;
    for (int i = 7; i >= 0; --i) begin
      if (fp_wait_q[fp_turn_q + i[2:0]]) fp_next = fp_turn_q + i[2:0];
    end
  end
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      fp_wait_q <= '0;
      fp_turn_q <= '0;
    end else if (fp_start) begin
      fp_wait_q[wid] <= 1'b0;
      fp_turn_q <= wid + 3'd1;
    end else if (exec_q && !cmd_hold_q && !pause_i && !done_pc && fp_denied) begin
      fp_wait_q[wid] <= 1'b1;
    end
  end

  // Every memory instruction is validated as a vector before issue. Store
  // acceptance and data return are tracked separately for the two apertures.
  assign mem_fp = opcode == 7'h07 || opcode == 7'h27;
  assign atomic = !ATTENTION_ONLY && opcode == 7'h2f;
  assign mem = opcode == 7'h03 || opcode == 7'h23 || mem_fp || atomic;
  openbpu4_lsu_decode #(.ROUTE_ONLY(ATTENTION_ONLY)) decode_addr (
    .instr_i(insn), .mask_i(mask), .base_i(a), .data_i(mem_fp ? fb : b), .ddr_bytes_i,
    .mem_o(op), .global_o(global_addr), .error_o(mem_error), .bad_addr_o(bad_addr)
  );
  assign fence_issue_o = !ATTENTION_ONLY && offer && opcode == 7'h0f && |mask;
  assign amo_issue_o = mem_grant && atomic && |mask;
  assign amo_global_o = global_addr;
  assign amo_op_o = op;
  assign amo_wid_o = wid;
  assign amo_fn_o = insn[31:27];
  assign mem_issue = mem_grant && !atomic && |mask;

  // A port keeps its last accepted warp until the next issue. Select the
  // next waiter strictly after it, wrapping once. No wait is possible
  // before the first acceptance because the empty port starts ready.
  function automatic contenders_t aperture_turn(input contenders_t waiting,
                                                input logic [2:0] last);
    contenders_t higher, pool;
    higher = waiting & (({LSU_WARPS{1'b1}} << last) << 1);
    pool = |higher ? higher : waiting;
    return |waiting ? (pool & (~pool + LSU_WARPS'(1))) : '1;
  endfunction
  assign sm_turn = aperture_turn(sm_wait_q, sm_dst.wid);
  assign gm_turn = aperture_turn(gm_wait_q, gm_dst.wid);
  assign contender = LSU_WARPS'(1) << wid;

  openbpu4_lsu_port smem_port (
    .clk, .rst_n, .issue_i(mem_issue && !global_addr), .ready_o(sm_ready),
    .wid_i(wid), .rd_i(rd), .funct3_i(fn), .fp_i(mem_fp), .op_i(op),
    .req_valid(lsu_smem_req_valid), .req_ready(lsu_smem_req_ready), .req(sm_req),
    .rsp_valid(lsu_smem_rsp_valid), .rsp_ready(lsu_smem_rsp_ready), .rsp(lsu_smem_rsp),
    .wb_ready_i(sm_wb_ready),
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
    .wb_ready_i(gm_wb_ready),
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

  assign is_cmd = opcode == 7'h5b &&
                  (funct7 <= 7'd1 || (ENABLE_IDX && funct7 == 7'd3 && fn == 3'd0) ||
                   (ENABLE_FOLD && funct7 == 7'd3 && fn == 3'd1) ||
                   (ENABLE_VEC && funct7 == 7'd3 && fn inside {3'd2,3'd3,3'd4}));
  assign start_warp = opcode == 7'h7b && csr == 12'h00c && fn == 0 && rd == 0;
  assign end_warp = insn == 32'h00e0007b;
  assign is_csr = opcode == 7'h73;
  assign fp_csr = is_csr && csr inside {12'h001, 12'h002, 12'h003, 12'h300};
  assign is_fp = opcode inside {7'h43, 7'h47, 7'h4b, 7'h4f, 7'h53};
  assign is_mul = !ATTENTION_ONLY && opcode inside {7'h33, 7'h3b} && funct7 == 1 && !fn[2];
  assign is_div = !ATTENTION_ONLY && opcode inside {7'h33, 7'h3b} && funct7 == 1 && fn[2];
  assign command = {insn[26:25], fn, rd, mask, a == {8{a[0]}}, b == {8{b[0]}}, a[0], b[0]};
  assign reads_a = is_fp ? src_int : (is_csr ? !fn[2] :
                   !(opcode inside {7'h37, 7'h17, 7'h6f, 7'h0f}));
  assign reads_b = opcode inside {7'h33, 7'h3b, 7'h5b, 7'h63, 7'h23, 7'h2f};
  assign reads_fa = is_fp && !src_int;
  assign reads_fb = (is_fp && use_b) || opcode == 7'h27;
  assign writes_x = is_fp ? dst_int : !(opcode inside {7'h63, 7'h23, 7'h27, 7'h07, 7'h7b, 7'h0f});
  assign writes_f = (is_fp && !dst_int) || opcode == 7'h07;
  assign writes_x_1cyc = !cmd_hold_q && writes_x && !is_cmd && !is_fp && !is_div && !is_mul &&
                         !mem && (rd != 5'd0) && (|mask);
  assign wb_stall = x_wbu_valid && writes_x_1cyc;
  // Commands and memory operations need only the operand scoreboard.
  // FP admission, warp control and divider stalls apply to other opcodes.
  wire operand_hazard =
    (reads_a && x_busy[rs1]) || (reads_b && x_busy[rs2]) ||
    (writes_x && x_busy[rd]) || (reads_fa && f_busy[rs1]) ||
    (reads_fb && f_busy[rs2]) || (is_fp && use_c && f_busy[rs3]) ||
    (writes_f && f_busy[rd]) || (is_cmd && funct7 == 0 && fn >= 6 && |f_busy[15:0]);
  always_comb begin
    hazard = operand_hazard;
    // Sources are captured at issue. A younger writer cannot clobber an
    // older operand, even if the Vortex request is still backpressured.
    fp_denied = is_fp && |mask && !hazard &&
                (!fp_ready || (|fp_wait_q && fp_next != wid));
    if (fp_denied) hazard = 1'b1;
    if ((fp_csr || end_warp) && fp_warp_busy) hazard = 1'b1;
    if (is_csr && csr == 12'h300 && |win_freg_busy_i[wid]) hazard = 1'b1;
    if (start_warp && !cta_q && fp_busy) hazard = 1'b1;
    if (is_mul && mul_valid_q) hazard = 1'b1;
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
      7'h7b: legal = start_warp || (end_warp && !(ENABLE_VEC && vec_owners[wid]));
      7'h5b: legal = is_cmd || (funct7 == 2 && !fn[2]);
      default: legal = is_fp && fp_legal;
    endcase
    if (ATTENTION_ONLY) begin
      if (opcode inside {7'h0f, 7'h2f}) legal = 1'b0;
      if (opcode inside {7'h33, 7'h3b} && funct7 == 1)
        legal = 1'b0;
      if (mem_fp && fn != 2) legal = 1'b0;
      if (start_warp && !cta_q && !operand_hazard && (!command.rs1_uniform || a[0] > 4))
        legal = 1'b0;
    end
  end

  // Abort needs presence on this edge. Selecting the first failing lane
  // and distinguishing MMIO from an aperture error only affects the report.
  wire active_exec = exec_q && !cmd_hold_q && !pause_i;
  assign fault_now_o = active_exec &&
    (done_pc ? (ENABLE_VEC && vec_owners[wid]) :
               (bad_pc || !legal || (!operand_hazard && mem && mem_error[1])));

  always_comb begin
    error_o = 0;
    bad_addr_o = pc;
    // A pre-CTA return has no END_WARP to reject a stranded PACK.
    if (active_exec && done_pc && ENABLE_VEC && vec_owners[wid])
      error_o = 4;
    if (active_exec && !done_pc) begin
      if (bad_pc) error_o = 1;
      else if (!legal) error_o = 4;
      else if (!hazard && mem && mem_error != 0) begin
        error_o = mem_error;
        bad_addr_o = bad_addr;
      end
    end
  end

  // The WBU takes one winner per file. AMO cannot retry. A one-cycle
  // integer writer that lost a grant holds execute for the next X slot.
  // The reservation never blocks a drain while the scheduler is paused.
  assign sm_wb_valid = |sm_dst.mask;
  assign gm_wb_valid = |gm_dst.mask;

  assign amo_req = !ATTENTION_ONLY && amo_done_i && (amo_dst_q.rd != 5'd0) && (|amo_dst_q.mask);
  assign async_req = async_ireg_wr_valid && (async_ireg_wr.rd != 5'd0) &&
                     (|async_ireg_wr.lane_mask);
  assign sm_x_req = sm_wb_valid && !sm_dst.fp && (sm_dst.rd != 5'd0);
  assign gm_x_req = gm_wb_valid && !gm_dst.fp && (gm_dst.rd != 5'd0);
  assign div_x_req = div_done && (div_dst_q.rd != 5'd0) && (|div_dst_q.mask);
  assign fp_x_req = fp_done && !fp_dst_q.fp && (fp_dst_q.rd != 5'd0) && (|fp_dst_q.mask);
  assign retire_x_any = |retire_x_req;

  // MUL owns X on the next beat unless a non-retryable AMO intervenes.
  // Its warp resumes only after the write. Other warps can still issue.
  assign mul_start = offer && is_mul && |mask && rd != 0;
  assign mul_grant = mul_valid_q && !amo_req;
  always_ff @(posedge clk) begin
    if (!rst_n) mul_valid_q <= 1'b0;
    else if (mul_start) begin
      mul_valid_q <= 1'b1;
      mul_dst_q <= {wid, rd, mask, 1'b0};
    end else if (mul_grant) mul_valid_q <= 1'b0;
  end
  assign amo_x_grant = amo_req;
  assign x_service = !amo_req && !mul_valid_q && !(retry_x_q && !pause_i);
  assign x_requests = {retire_x_any, fp_x_req, div_x_req, gm_x_req, sm_x_req, async_req};
  openbpu4_wb_arbiter #(.N(6)) x_arb (
    .clk, .rst_n, .enable_i(x_service), .req_i(x_requests),
    .grant_o({retire_x_grant_any, fp_x_grant, div_x_grant, gm_x_grant, sm_x_grant,
              async_x_grant})
  );
  openbpu4_wb_arbiter #(.N(8)) retire_arb (
    .clk, .rst_n, .enable_i(retire_x_grant_any),
    .req_i(retire_x_req), .grant_o(retire_x_grant)
  );
  // A nonempty enabled arbiter always awards one slot. Keep the stall
  // decision off the high-fanout data selects. Only actual grants retire.
  assign x_wbu_valid = amo_req || mul_valid_q || (x_service && |x_requests);

  assign fp_f_req = fp_done && fp_dst_q.fp && (|fp_dst_q.mask);
  assign sm_f_req = sm_wb_valid && sm_dst.fp;
  assign gm_f_req = gm_wb_valid && gm_dst.fp;
  assign win_f_req = win_freg_wr_valid && (|win_freg_wr.lane_mask);

  openbpu4_wb_arbiter #(.N(4)) f_arb (
    .clk, .rst_n, .enable_i(1'b1),
    .req_i({win_f_req, gm_f_req, sm_f_req, fp_f_req}),
    .grant_o({win_f_grant, gm_f_grant, sm_f_grant, fp_f_grant})
  );
  assign f_wbu_valid = fp_f_req || sm_f_req || gm_f_req || win_f_req;

  assign async_ireg_wr_ready = !async_req || async_x_grant;
  assign win_freg_wr_ready = !win_f_req || win_f_grant;
  assign div_accept = !div_x_req || div_x_grant;
  assign fp_accept = fp_dst_q.fp ? (!fp_f_req || fp_f_grant) : (!fp_x_req || fp_x_grant);
  assign sm_wb_ready = sm_dst.fp ? (!sm_f_req || sm_f_grant) : (!sm_x_req || sm_x_grant);
  assign gm_wb_ready = gm_dst.fp ? (!gm_f_req || gm_f_grant) : (!gm_x_req || gm_x_grant);

  always_comb begin
    retire_win_w = 3'd0;
    for (int w = 7; w >= 0; --w) begin
      if (retire_x_grant[w]) retire_win_w = 3'(w);
    end
  end

  // is_cmd implies legal and excludes memory operations and single-cycle
  // X writes. Keep the AMO drain check independent of FP admission and
  // memory fault classification. A held request still survives a pause.
  // LSU readiness and address faults qualify only memory operations.
  // Memory never competes for the single-cycle X slot.
  wire can_offer = active_exec && !done_pc && !bad_pc && !hazard && legal;
  wire cmd_offer = active_exec && !done_pc && !bad_pc && is_cmd && !operand_hazard;
  assign offer = can_offer && !wb_stall;
  // A command already offered must drain even while paused. A scalar X
  // loser retains its retry priority. Neither a speculative return nor a
  // paused slot owns a memory transaction. Revisit a displaced warp first.
  assign hold_slot = cmd_hold_q ? !req_ready[wid] :
                     (pause_i || (can_offer && wb_stall) || (cmd_offer && !req_ready[wid]) ||
                      (slot_hit && mul_valid_q && mul_dst_q.wid == wid));
  // Both access errors (2 and 3) set bit 1. Bit 0 identifies the first
  // bad lane's error class and need not feed either port's issue path.
  wire mem_candidate = can_offer && mem && !mem_error[1];
  wire sm_admit = sm_ready && |(sm_turn & contender);
  wire gm_admit = gm_ready && |(gm_turn & contender);
  assign mem_grant = mem_candidate &&
                     (atomic || mask == 0 || (global_addr ? gm_admit : sm_admit));
  // Retry the same architectural PC, including when another waiter
  // owns an otherwise ready port. No packet or drain credit is allocated.
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      sm_wait_q <= '0;
      gm_wait_q <= '0;
    end else if (mem_candidate && !atomic && |mask) begin
      if (global_addr) gm_wait_q <= gm_admit ? gm_wait_q & ~contender : gm_wait_q | contender;
      else sm_wait_q <= sm_admit ? sm_wait_q & ~contender : sm_wait_q | contender;
    end
  end
  assign issue = cmd_hold_q ? req_ready[wid] :
                 (mem_grant || (offer && !mem && (!is_cmd || req_ready[wid])));
  assign fp_start = offer && is_fp && |mask;
  assign div_start = offer && is_div && |mask;
  assign req_valid = (cmd_hold_q || cmd_offer) ? (8'b1 << wid) : '0;
  assign req = {8{cmd_hold_q ? cmd_req_q : command}};
  assign rsp_ready = '1;
  for (genvar w = 0; w < 8; ++w) begin : gen_retire
    assign incoming[w] = {rsp[w].rd, rsp[w].is_async_win, rsp[w].park_warp,
                          rsp[w].status[STATUS_W-1:0]};
    assign answer[w] = rsp_valid[w] ? incoming[w] : saved_q[w];
    assign retire_ready[w] = pending_q[w] && (answered_q[w] || rsp_valid[w]) &&
                             (!answer[w].park_warp || woke_q[w] || warp_woke_i[w]);
    // Only retained response and wake tokens enter X arbitration. A live
    // synchronous writer cannot use the no-write retirement shortcut.
    assign retire_x_req[w] = pending_q[w] && answered_q[w] && !saved_q[w].is_async_win &&
                             saved_q[w].rd != 0 && (!saved_q[w].park_warp || woke_q[w]);
    assign retire[w] = retire_x_grant[w] ||
                       (retire_ready[w] && (answer[w].is_async_win || answer[w].rd == 0));
  end

  // Status 11 represents a rejected command. Expand the error to a
  // 32-bit word, then zero extend it just like the generic response.
  wire [STATUS_W-1:0] retire_code = saved_q[retire_win_w].status;
  wire [31:0] retire_status = ATTENTION_ONLY ? {{31{retire_code[1]}}, retire_code[0]} :
                                              32'(retire_code);
  always_comb begin
    x_we = 1'b0;
    x_waddr = '0;
    x_wmask = '0;
    x_wdata = '0;
    if (rst_n && !cancel_i) begin
      if (amo_x_grant) begin
        x_we = 1'b1;
        x_waddr = {amo_dst_q.wid, amo_dst_q.rd};
        x_wmask = amo_dst_q.mask;
        x_wdata = amo_result_i;
      end else if (mul_grant) begin
        x_we = 1'b1;
        x_waddr = {mul_dst_q.wid, mul_dst_q.rd};
        x_wmask = mul_dst_q.mask;
        x_wdata = mul_result;
      end else if (async_x_grant) begin
        x_we = 1'b1;
        x_waddr = {async_ireg_wr.wid, async_ireg_wr.rd};
        x_wmask = async_ireg_wr.lane_mask;
        for (int l = 0; l < 8; ++l) x_wdata[l] = async_ireg_wr.data[64*l +: 64];
      end else if (sm_x_grant) begin
        x_we = 1'b1;
        x_waddr = {sm_dst.wid, sm_dst.rd};
        x_wmask = sm_dst.mask;
        x_wdata = sm_data;
      end else if (gm_x_grant) begin
        x_we = 1'b1;
        x_waddr = {gm_dst.wid, gm_dst.rd};
        x_wmask = gm_dst.mask;
        x_wdata = gm_data;
      end else if (div_x_grant) begin
        x_we = 1'b1;
        x_waddr = {div_dst_q.wid, div_dst_q.rd};
        x_wmask = div_dst_q.mask;
        x_wdata = div_result;
      end else if (fp_x_grant) begin
        x_we = 1'b1;
        x_waddr = {fp_dst_q.wid, fp_dst_q.rd};
        x_wmask = fp_dst_q.mask;
        x_wdata = fp_result;
      end else if (retire_x_grant_any) begin
        x_we = 1'b1;
        x_waddr = {retire_win_w, saved_q[retire_win_w].rd};
        x_wmask = 8'hff;
        x_wdata = {8{{32'b0, retire_status}}};
      end else if (offer && writes_x_1cyc) begin
        x_we = 1'b1;
        x_waddr = {wid, rd};
        x_wmask = mask;
        x_wdata = result;
      end
    end
  end

  always_comb begin
    f_we = rst_n && !cancel_i && f_wbu_valid;
    f_waddr = '0;
    f_wmask = '0;
    f_wdata = '0;
    if (fp_f_grant) begin
      f_waddr = {fp_dst_q.wid, fp_dst_q.rd};
      f_wmask = fp_dst_q.mask;
      f_wdata = fp_result;
    end else if (sm_f_grant) begin
      f_waddr = {sm_dst.wid, sm_dst.rd};
      f_wmask = sm_dst.mask;
      f_wdata = sm_data;
    end else if (gm_f_grant) begin
      f_waddr = {gm_dst.wid, gm_dst.rd};
      f_wmask = gm_dst.mask;
      f_wdata = gm_data;
    end else if (win_f_grant) begin
      f_waddr = {win_freg_wr.wid, 1'b0, win_freg_wr.freg_idx};
      f_wmask = win_freg_wr.lane_mask;
      for (int l = 0; l < 8; ++l)
        f_wdata[l] = {32'hffff_ffff, win_freg_wr.data32[32*l +: 32]};
    end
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
      slot_valid_q <= 1'b0;
      return_valid_q <= 1'b0;
      return_wid_q <= '0;
      cmd_hold_q <= 1'b0;
      cmd_req_q <= '0;
      retry_x_q <= 1'b0;
      idle_o <= 1'b0;
      cta_q <= 1'b0;
      closing_q <= 1'b0;
      pending_q <= '0;
      answered_q <= '0;
      woke_q <= '0;
    end else begin
      cycles_q <= cycles_q + 1'b1;
      return_valid_q <= available && !hold_slot;
      if (!hold_slot) begin
        return_wid_q <= chosen;
        return_pc_q <= fetch_o;
        if (available) rr_q <= chosen + 3'd1;
        slot_valid_q <= return_valid_q;
        wid <= return_wid_q;
        slot_pc_q <= return_pc_q;
        insn <= instr_i;
      end else if (return_valid_q) begin
        rr_q <= return_wid_q;
      end
      if (cmd_hold_q) begin
        if (req_ready[wid]) cmd_hold_q <= 1'b0;
      end else if (exec_q && !pause_i) begin
        retry_x_q <= can_offer && wb_stall;
        if (cmd_offer && !req_ready[wid]) begin
          cmd_hold_q <= 1'b1;
          cmd_req_q <= command;
        end
        if (done_pc && !fp_busy && !(ENABLE_VEC && vec_owners[wid])) idle_o <= 1'b1;
      end
      if (issue) begin
        pc_q[wid] <= cmd_hold_q ? next_pc : target;
        if (!is_cmd && !cmd_hold_q) retired_q[wid] <= retired_q[wid] + 1'b1;
        if (div_start) div_dst_q <= {wid, rd, mask, 1'b0};
        if (amo_issue_o) amo_dst_q <= {wid, rd, mask, 1'b0};
        if (!cmd_hold_q && is_csr && csr_write) begin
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
        if (!cmd_hold_q && start_warp && !cta_q && command.rs1_uniform && a[0] <= (ATTENTION_ONLY ? 64'd4 : 64'd8)) begin
          cta_q <= 1'b1;
          for (int w = 0; w < 8; ++w) begin
            active_q[w] <= w == 0 || 64'(w) < a[0];
            mask_q[w] <= '1;
            pc_q[w] <= next_pc;
          end
        end
        if (!cmd_hold_q && end_warp && cta_q) begin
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
      if (fp_done && fp_accept) begin
        fcsr_q[fp_dst_q.wid][4:0] <= fcsr_q[fp_dst_q.wid][4:0] | flags;
        fs_q[fp_dst_q.wid] <= 2'b11;
      end
      // Scalar pipeline results can retire while a vector has parked this
      // warp. Preserve both flag sets on a simultaneous publication.
      if (ENABLE_VEC && vec_publish) begin
        fcsr_q[vec_wid][4:0] <= fcsr_q[vec_wid][4:0] | vec_flags |
            ((fp_done && fp_accept && fp_dst_q.wid == vec_wid) ? flags : 5'd0);
        fs_q[vec_wid] <= 2'b11;
      end
      if (sm_dst.fp && sm_wb_valid && sm_wb_ready) fs_q[sm_dst.wid] <= 2'b11;
      if (gm_dst.fp && gm_wb_valid && gm_wb_ready) fs_q[gm_dst.wid] <= 2'b11;
      if (win_freg_wr_valid && win_freg_wr_ready && win_freg_wr.set_dirty_fs)
        fs_q[win_freg_wr.wid] <= 2'b11;
      for (int w = 0; w < 8; ++w) begin
        if (req_valid[w] && req_ready[w]) pending_q[w] <= 1'b1;
        if (rsp_valid[w]) begin
          saved_q[w] <= incoming[w];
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
`ifndef SYNTHESIS
  initial assert ($bits(command) == 148 && $bits(rsp[0]) == 42);
  // Independent cyclic walk for the reservation check. A free port
  // may have promised its next acceptance to a different warp.
  function automatic logic owns_turn(input contenders_t waiting, input logic [2:0] last,
                                     input logic [2:0] current);
    int unsigned index;
    for (int unsigned i = 1; i <= LSU_WARPS; ++i) begin
      index = (int'(last) + i) % LSU_WARPS;
      if (waiting[index]) return index == int'(current);
    end
    return 1'b1;
  endfunction
  always_ff @(posedge clk) if (rst_n) begin
    if ($test$plusargs("trace") && HART_ID == 0 && issue)
      $display("issue %d warp=%0d pc=%h insn=%h mask=%h a=%h b=%h dst=%h",
               cycles_q, wid, pc, insn, mask, a[0], b[0], result[0]);
    assert ((rsp_valid & ~pending_q) == 0 && (rsp_valid & answered_q) == 0);
    assert ((retire_x_grant & ~retire_x_req) == 0);
    assert (issue == (cmd_hold_q ? req_ready[wid] :
            (active_exec && !done_pc && !hazard && error_o == 0 && !wb_stall &&
             (!is_cmd || req_ready[wid]) &&
             (!mem || atomic || mask == 0 ||
              (global_addr ? gm_ready && owns_turn(gm_wait_q, gm_dst.wid, wid) :
                             sm_ready && owns_turn(sm_wait_q, sm_dst.wid, wid))))));
    assert (!mem_grant || (!wb_stall && issue && !fault_now_o));
    if (can_offer && mem) assert (mem_error[1] == (|mem_error));
    if (mem_candidate) begin
      if (mask == 0) assert (!global_addr);
      for (int i = 0; i < 8; ++i)
        if (mask[i]) assert (global_addr == (op.addr[i] >= DdrBase));
    end
    assert ((offer && writes_x_1cyc) == (issue && writes_x_1cyc));
    assert ((warp_woke_i & ~pending_q) == 0);
    assert (!cta_close_ack_i || (closing_q && cta_q));
    assert (!(issue && pending_q[wid]));
    if (exec_q) assert (!smem_blocked[wid]);
    if (closing_q || idle_o || cta_close_ack_i) assert (!fp_busy && fp_wait_q == '0);
    if (closing_q || idle_o || cta_close_ack_i) assert (!(|sm_wait_q || |gm_wait_q));
    assert (!(|(sm_wait_q & gm_wait_q)));
    assert (((sm_wait_q | gm_wait_q) & ~active_q[LSU_WARPS-1:0]) == '0);
    if (|sm_wait_q) assert ($onehot(sm_turn) && |(sm_turn & sm_wait_q));
    if (|gm_wait_q) assert ($onehot(gm_turn) && |(gm_turn & gm_wait_q));
    if (active_exec && |((sm_wait_q | gm_wait_q) & contender))
      assert (mem_candidate && !atomic && |mask && (global_addr == |(gm_wait_q & contender)));
    assert ((fp_wait_q & ~active_q) == '0);
    if (exec_q && fp_wait_q[wid]) assert (is_fp && |mask && (fp_denied || !hazard));
    if (issue && !cmd_hold_q && (fp_csr || end_warp)) assert (!fp_warp_busy);
    if (fp_start) begin
      assert (fp_ready && !(dst_int ? x_busy[rd] : f_busy[rd]));
      assert (!(src_int ? x_busy[rs1] : f_busy[rs1]));
      assert (!(use_b && f_busy[rs2]) && !(use_c && f_busy[rs3]));
    end
    if (fp_done && fp_accept) begin
      if (fp_dst_q.fp) begin
        assert (fp_f_grant);
      end else if (fp_dst_q.rd != 0) begin
        assert (fp_x_grant);
      end
      assert (active_q[fp_dst_q.wid]);
    end
    assert (fault_now_o == (|error_o));
    assert (cmd_offer == (offer && is_cmd));
    assert (x_wbu_valid == (amo_x_grant || mul_grant || async_x_grant || sm_x_grant ||
                            gm_x_grant || div_x_grant || fp_x_grant || retire_x_grant_any));
    assert (!(x_wbu_valid && issue && writes_x_1cyc));
    if (mul_valid_q) assert (!(exec_q && wid == mul_dst_q.wid) && !mul_start && mul_dst_q.rd != 0);
    if (issue || fault_now_o || |req_valid) assert (exec_q && slot_pc_q == pc[14:2]);
    if (retry_x_q) assert (exec_q && writes_x_1cyc);
    if (ATTENTION_ONLY) begin
      for (int w = 0; w < 8; ++w)
        if (rsp_valid[w]) assert (rsp[w].status inside {32'd0, 32'd1, 32'hffff_ffff});
      assert (active_q[7:4] == 0 && !amo_issue_o && !fence_issue_o && !div_start);
      if (x_we) assert (!x_waddr[7]);
      if (f_we) begin
        assert (!f_waddr[7]);
        for (int l = 0; l < 8; l++)
          if (f_wmask[l]) assert (&f_wdata[l][63:32]);
      end
      if (win_freg_rd_req_valid) assert (!win_freg_rd_req.wid[2]);
    end
    if (cancel_i) assert (!x_we && !f_we);
    assert ($onehot0({amo_x_grant, mul_grant, async_x_grant, sm_x_grant, gm_x_grant,
                      div_x_grant, fp_x_grant, retire_x_grant_any, issue && writes_x_1cyc}));
    assert ($onehot0({fp_f_grant, sm_f_grant, gm_f_grant, win_f_grant}));
    if (issue && csr == 12'hf14 && is_csr && !cmd_hold_q) assert (result[0] == 64'(HART_ID));
  end
  for (genvar w = 0; w < 8; ++w) begin : gen_cmd_hold_sva
    assert property (@(posedge clk) disable iff (!rst_n)
      req_valid[w] && !req_ready[w] |=> req_valid[w] && $stable(req[w]));
  end
`endif
endmodule
