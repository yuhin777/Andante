// Ordered line generation with four independently returning, pre-reserved tags.
module openbpu4_idx_fetch import openbpu4_pkg::*;
#(parameter int unsigned DOT_P = 4) (
  input logic clk, rst_n, cta_active_i, cta_clear,
  input logic job_init_valid,
  input idx_job_cfg_t job_cfg,
  input logic grp_fetch_req_valid,
  output logic grp_fetch_req_ready,
  input idx_grp_req_t grp_fetch_req,
  output logic setup_ready_o,
  output logic [1:0] slot_ready_o, slot_busy_o,
  output logic fetch_drained_o,
  input logic [1:0] slot_release_i,
  input logic op_sram_rd_en_i,
  input logic [6:0] op_sram_rd_addr_i,
  output logic [511:0] op_sram_rd_data_o,
  output logic idx_rd_req_valid,
  input logic idx_rd_req_ready,
  output idx_l2_rd_req_t idx_rd_req,
  input logic idx_rd_rsp_valid,
  output logic idx_rd_rsp_ready,
  input idx_l2_rd_rsp_t idx_rd_rsp,
  output idx_fetch_perf_t idx_fetch_perf_o,
  output logic [1:0] fetch_stall_mask_o,
  output logic key_rsp_o
);
  typedef enum logic [2:0] {IDLE, QVAL, QSCALE, WEIGHT, KEYS} phase_t;
  typedef enum logic [1:0] {SETUP, SLOT0, SLOT1} owner_t;
  phase_t phase_q, phase_d;
  logic [6:0] offset_q, offset_d, vectors, qval_lines, qscale_lines, setup_lines;
  logic [6:0] qval_lines_q, qscale_lines_q, remaining_q;
  idx_job_cfg_t cfg_q;
  idx_grp_req_t group_q;

  logic run, group_fire, req_valid_q, req_fire, rsp_fire, alloc;
  logic [3:0] tag_busy_q, transferred;
  logic [3:0][6:0] tag_dest_q;
  owner_t tag_owner_q [4];
  owner_t next_owner, rsp_owner;
  logic [1:0] free_tag, rsp_tag;
  logic [57:0] next_line;
  logic [6:0] next_dest, wr_addr;
  logic wr_en, no_tag, stalled_offer, miss_wait;
  (* ram_style = "block" *) logic [511:0] operand_mem [106];

  assign run = rst_n && !cta_clear;
  assign grp_fetch_req_ready = run && !job_init_valid && setup_ready_o && !slot_busy_o[grp_fetch_req.slot];
  assign group_fire = grp_fetch_req_valid && grp_fetch_req_ready;
  assign idx_rd_req_valid = run && req_valid_q;
  assign idx_rd_rsp_ready = run;
  assign req_fire = idx_rd_req_valid && idx_rd_req_ready;
  assign rsp_fire = idx_rd_rsp_valid && idx_rd_rsp_ready;
  assign fetch_drained_o = phase_q == IDLE && !req_valid_q && tag_busy_q == '0 && slot_busy_o == '0;

  // Setup and the two slot fills are serialized by the controller. Each starts
  // only after the preceding cursor's last response, so one count suffices.
  assign vectors = job_cfg.mode == 2'd1 ? 7'd64 : {1'b0, job_cfg.rows};
  assign qval_lines = (vectors + 7'd7) & ~7'd7;
  assign qscale_lines = job_cfg.mode == 2'd2 ? 7'd0 : ((vectors + 7'd15) >> 4);
  assign setup_lines = qval_lines + qscale_lines + (job_cfg.mode == 2'd1 ? 7'd4 : 7'd0);

  // A transfer may refill the offer immediately, including across plane boundaries.
  always_comb begin
    phase_d = phase_q;
    offset_d = offset_q;
    if (req_fire) begin
      offset_d = offset_q + 7'd1;
      case (phase_q)
        QVAL: if (offset_q + 7'd1 == qval_lines_q) begin
          phase_d = cfg_q.mode == 2'd2 ? IDLE : QSCALE;
          offset_d = '0;
        end
        QSCALE: if (offset_q + 7'd1 == qscale_lines_q) begin
          phase_d = cfg_q.mode == 2'd1 ? WEIGHT : IDLE;
          offset_d = '0;
        end
        WEIGHT: if (offset_q == 7'd3) phase_d = IDLE;
        KEYS: if (offset_q == (cfg_q.mode == 2'd2 ? 7'd15 : 7'd16)) begin
          phase_d = IDLE;
          offset_d = offset_q;
        end
        default: phase_d = IDLE;
      endcase
    end
    next_owner = SETUP;
    case (phase_d)
      QVAL: begin
        next_line = cfg_q.qval_line + {51'd0, offset_d};
        next_dest = offset_d;
      end
      QSCALE: begin
        next_line = cfg_q.qscale_line + {51'd0, offset_d};
        next_dest = 7'd64 + offset_d;
      end
      WEIGHT: begin
        next_line = cfg_q.weight_line + {51'd0, offset_d};
        next_dest = 7'd68 + offset_d;
      end
      KEYS: begin
        next_owner = group_q.slot ? SLOT1 : SLOT0;
        next_dest = (group_q.slot ? 7'd89 : 7'd72) + offset_d;
        if (offset_d == 7'd16) next_line = cfg_q.kscale_line + {42'd0, group_q.group};
        else next_line = cfg_q.kval_line +
                         {38'd0, group_q.group[15:1], offset_d[3], group_q.group[0], offset_d[2:0]};
      end
      default: begin
        next_line = '0;
        next_dest = '0;
      end
    endcase
  end

  // A returning tag is still occupied for this edge's priority encoder.
  always_comb begin
    free_tag = 2'd3;
    for (int t = 2; t >= 0; t--) begin
      if (!tag_busy_q[t]) free_tag = 2'(t);
    end
    transferred = tag_busy_q;
    if (req_valid_q) transferred[idx_rd_req.burst_tag[1:0]] = 1'b0;
  end
  assign alloc = run && (!req_valid_q || req_fire) && phase_d != IDLE && !(&tag_busy_q);
  assign rsp_tag = idx_rd_rsp.burst_tag[1:0];
  assign rsp_owner = tag_owner_q[rsp_tag];
  assign wr_addr = tag_dest_q[rsp_tag];
  assign wr_en = rsp_fire && !idx_rd_rsp.err && !idx_rd_rsp.burst_tag[2] && transferred[rsp_tag];
  assign key_rsp_o = wr_en && rsp_owner != SETUP;
  always_ff @(posedge clk) begin
    if (wr_en) operand_mem[wr_addr] <= idx_rd_rsp.data;
    if (run && op_sram_rd_en_i) op_sram_rd_data_o <= operand_mem[op_sram_rd_addr_i];
  end

  always_ff @(posedge clk) begin
    if (!run || job_init_valid) begin
      phase_q <= run && job_cfg.live_keys_j != '0 ? QVAL : IDLE;
      offset_q <= '0;
      remaining_q <= run && job_cfg.live_keys_j != '0 ? setup_lines : '0;
      setup_ready_o <= 1'b0;
      slot_busy_o <= '0;
      slot_ready_o <= '0;
      req_valid_q <= 1'b0;
      tag_busy_q <= '0;
      if (run) begin
        cfg_q <= job_cfg;
        qval_lines_q <= qval_lines;
        qscale_lines_q <= qscale_lines;
      end
    end else begin
      phase_q <= phase_d;
      offset_q <= offset_d;
      slot_busy_o <= slot_busy_o & ~slot_release_i;
      slot_ready_o <= slot_ready_o & ~slot_release_i;
      if (group_fire) begin
        phase_q <= KEYS;
        offset_q <= '0;
        remaining_q <= cfg_q.mode == 2'd2 ? 7'd16 : 7'd17;
        group_q <= grp_fetch_req;
        slot_busy_o[grp_fetch_req.slot] <= 1'b1;
        slot_ready_o[grp_fetch_req.slot] <= 1'b0;
      end
      if (!req_valid_q || req_fire) req_valid_q <= alloc;
      if (alloc) begin
        idx_rd_req.line_addr <= next_line;
        idx_rd_req.burst_tag <= {1'b0, free_tag};
        tag_busy_q[free_tag] <= 1'b1;
        tag_owner_q[free_tag] <= next_owner;
        tag_dest_q[free_tag] <= next_dest;
      end
      if (wr_en) begin
        tag_busy_q[rsp_tag] <= 1'b0;
        remaining_q <= remaining_q - 7'd1;
        if (remaining_q == 7'd1) begin
          if (rsp_owner == SETUP) setup_ready_o <= 1'b1;
          else slot_ready_o[rsp_owner == SLOT1] <= 1'b1;
        end
      end
    end
  end

  assign no_tag = run && phase_q != IDLE && !req_valid_q && (&tag_busy_q);
  assign stalled_offer = idx_rd_req_valid && !idx_rd_req_ready;
  assign miss_wait = run && (|transferred) && !rsp_fire;
  assign fetch_stall_mask_o = {no_tag, stalled_offer || miss_wait};
  always_ff @(posedge clk) begin
    if (!run) idx_fetch_perf_o <= '0;
    else if (cta_active_i) begin
      if (req_fire) idx_fetch_perf_o.l2_rd_req_bytes <= idx_fetch_perf_o.l2_rd_req_bytes + 64'd64;
      if (rsp_fire) idx_fetch_perf_o.l2_rd_rsp_bytes <= idx_fetch_perf_o.l2_rd_rsp_bytes + 64'd64;
      if (no_tag)
        idx_fetch_perf_o.stall_tag_busy_cycles <= idx_fetch_perf_o.stall_tag_busy_cycles + 64'd1;
      if (stalled_offer)
        idx_fetch_perf_o.stall_l2_req_cycles <= idx_fetch_perf_o.stall_l2_req_cycles + 64'd1;
      if (miss_wait)
        idx_fetch_perf_o.stall_miss_wait_cycles <= idx_fetch_perf_o.stall_miss_wait_cycles + 64'd1;
    end
  end

`ifndef SYNTHESIS
  // The cursor still counts the held offer. Only transferred tags add
  // outstanding responses to the as-yet untransferred part of the plane.
  logic [6:0] unsent;
  always_comb begin
    case (phase_q)
      QVAL: unsent = qval_lines_q + qscale_lines_q +
                     (cfg_q.mode == 2'd1 ? 7'd4 : 7'd0) - offset_q;
      QSCALE: unsent = qscale_lines_q + (cfg_q.mode == 2'd1 ? 7'd4 : 7'd0) - offset_q;
      WEIGHT: unsent = 7'd4 - offset_q;
      KEYS: unsent = (cfg_q.mode == 2'd2 ? 7'd16 : 7'd17) - offset_q;
      default: unsent = '0;
    endcase
  end
  always_ff @(posedge clk) if (run) begin
    assert (remaining_q == unsent + 7'($countones(transferred)));
    if (req_valid_q) assert (!idx_rd_req.burst_tag[2] && tag_busy_q[idx_rd_req.burst_tag[1:0]]);
    if (alloc) assert (!tag_busy_q[free_tag]);
    if (wr_en) begin
      case (rsp_owner)
        SETUP: assert (!setup_ready_o && wr_addr < 7'd72);
        SLOT0: assert (slot_busy_o[0] && !slot_ready_o[0] && wr_addr >= 7'd72 && wr_addr < 7'd89);
        SLOT1: assert (slot_busy_o[1] && !slot_ready_o[1] && wr_addr >= 7'd89 && wr_addr < 7'd106);
        default: assert (1'b0);
      endcase
    end
  end
  assert property (@(posedge clk) disable iff (!run) rsp_fire |=> !tag_busy_q[$past(rsp_tag)]);
  assert property (@(posedge clk) !run |-> !(idx_rd_req_valid || idx_rd_rsp_ready || wr_en));
  assert property (@(posedge clk) disable iff (!run) idx_rd_req_valid && !idx_rd_req_ready
                   |=> idx_rd_req_valid && $stable(idx_rd_req));
  assert property (@(posedge clk) disable iff (!run) job_init_valid |-> fetch_drained_o);
  assert property (@(posedge clk) disable iff (!run) group_fire |-> remaining_q == '0 &&
                   grp_fetch_req.live >= 5'd1 && grp_fetch_req.live <= 5'd16);
  assert property (@(posedge clk) disable iff (!run) rsp_fire |-> wr_en && remaining_q != '0 &&
                   wr_addr < 7'd106 && (!alloc || free_tag != rsp_tag));
  assert property (@(posedge clk) disable iff (!run) wr_en && remaining_q == 7'd1 |-> phase_q == IDLE);
  assert property (@(posedge clk) disable iff (!run) op_sram_rd_en_i |-> op_sram_rd_addr_i < 7'd106 &&
                   (!wr_en || op_sram_rd_addr_i != wr_addr) &&
                   (op_sram_rd_addr_i < 7'd72 ? setup_ready_o : slot_ready_o[op_sram_rd_addr_i >= 7'd89]));
  assert property (@(posedge clk) disable iff (!run) (slot_release_i & ~slot_ready_o) == '0);
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear |-> fetch_drained_o);
`endif
endmodule
