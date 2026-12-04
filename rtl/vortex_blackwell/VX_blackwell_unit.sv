// Vortex v3.0 core execution unit wrapper for the single-TC M32N64
// Blackwell-style Tensor Core subsystem (vbw_subsystem_top).
//
// Reset polarity boundary: Vortex drives active-high synchronous `reset`;
// all internal logic and submodules use active-low synchronous `rst_n`.

`include "VX_define.vh"
`default_nettype none

module VX_blackwell_unit
  import VX_gpu_pkg::*;
  import vbw_pkg::*;
(
  input  logic                clk,
  input  logic                reset,
  input  logic                blackwell_cta_retired,
  output logic                blackwell_backend_busy,
  output logic                blackwell_unit_idle,
  VX_txbar_bus_if.master      mma_txbar_bus_if,
`ifdef VX_BLACKWELL_METRICS
  input  logic                dxa_issue,
  input  logic                dxa_release,
  input  logic                tcu_beats_dxa,
`endif
  VX_dispatch_if.slave        dispatch_if,
  VX_commit_if.master         commit_if,
`ifdef PERF_ENABLE
  output tcu_perf_t           tcu_perf,
`endif
  VX_mem_bus_if.master        tcu_lmem_if
);
  localparam int LOCAL_MEM_BYTES   = (1 << `VX_CFG_LMEM_LOG_SIZE);
  localparam int SMEM_TAG_W        = $bits(vbw_smem_tag_t);
  // Depth 8 covers LMEM latencies up to 7 cycles without throttling 1/cycle TC refills.
  localparam int SMEM_TAG_DEPTH    = 8;
  localparam int SMEM_TAG_COUNT_W  = $clog2(SMEM_TAG_DEPTH + 1);

`ifndef SYNTHESIS
  initial begin
    if (!`VX_CFG_EXT_F_ENABLED || (`VX_CFG_XLEN != 32) || (`VX_CFG_NUM_THREADS != 32)
        || (`VX_CFG_SIMD_WIDTH != 32) || (`VX_CFG_ISSUE_WIDTH != 1)
        || ((`VX_CFG_LMEM_NUM_BANKS * LSU_WORD_SIZE) != 128)
        || (`VX_CFG_BLACKWELL_TMEM_COLUMNS != TMEM_COLS)) begin
      $fatal(1, "VX_blackwell_unit requires RV32F, 32 threads/SIMD lanes, issue width 1, 128 B LMEM DMA, and 512 TMEM columns");
    end
  end
`endif

  // Explicit active-high Vortex reset -> active-low subsystem reset boundary
  logic rst_n;
  assign rst_n = !reset;

  // ---------------------------------------------------------------------------
  // Dispatch / Commit FSM state
  // ---------------------------------------------------------------------------
  typedef enum logic [2:0] {
    ST_IDLE        = 3'd0,
    ST_MMA_ISSUE   = 3'd1,
    ST_WIN_LAUNCH  = 3'd2,
    ST_WIN_LD_WAIT = 3'd3,
    ST_WIN_ST_FEED = 3'd4,
    ST_WIN_ST_WAIT = 3'd5,
    ST_COMMIT      = 3'd6
  } state_e;

  // Compact latched instruction state: drops unused rs3_data (1,024 flops) and
  // rs1_data[4..31] (896 flops) by checking window base uniformity at capture.
  typedef struct packed {
    logic [UUID_WIDTH-1:0]                  uuid;
    logic [ISSUE_WIS_W-1:0]                 wis;
    logic [NCTA_WIDTH-1:0]                  cta_id;
    logic [SIMD_IDX_W-1:0]                  sid;
    logic [`VX_CFG_SIMD_WIDTH-1:0]          tmask;
    logic [PC_BITS-1:0]                     PC;
    logic                                   wb;
    logic [NUM_XREGS-1:0]                   wr_xregs;
    logic [NUM_REGS_BITS-1:0]               rd;
    logic [BYTESEL_BITS-1:0]                bytesel;
    logic [INST_OP_BITS-1:0]                op_type;
    logic [3:0]                             step_m;
    logic                                   sop;
    logic                                   eop;
    logic                                   base_uniform;
    logic [3:0][TMEM_CELL_W-1:0]            rs1_desc;
    logic [TMEM_ROWS-1:0][TMEM_CELL_W-1:0]  rs2_data;
  } vbw_inst_t;

  state_e                                 state_q, state_d;
  vbw_inst_t                              inst_q, inst_d;
  logic [TMEM_ROWS-1:0][TMEM_CELL_W-1:0]  result_q, result_d;
  logic                                   cta_active_q, cta_active_d;
  logic [NCTA_WIDTH-1:0]                  cta_owner_q, cta_owner_d;
  logic                                   retire_pending_q, retire_pending_d;

  assign blackwell_unit_idle = (state_q == ST_IDLE);

  // ---------------------------------------------------------------------------
  // Subsystem interconnect signals
  // ---------------------------------------------------------------------------
  logic                                   cmd_req_valid;
  logic                                   cmd_req_ready;
  logic [31:0]                            cmd_rsp_status;

  logic                                   bar_ev_valid;
  logic                                   bar_ev_ready;
  logic [BAR_ADDR_W-1:0]                  bar_ev_addr;

  logic                                   smem_rd_req_valid;
  logic                                   smem_rd_req_ready;
  logic [8:0]                             smem_rd_req_line;
  vbw_smem_tag_t                          smem_rd_req_tag;
  logic                                   smem_rd_rsp_valid;
  logic                                   smem_rd_rsp_ready;
  logic [1023:0]                          smem_rd_rsp_data;
  vbw_smem_tag_t                          smem_rd_rsp_tag;

  logic [0:0]                                            win_req_valid;
  logic [0:0]                                            win_req_ready;
  logic [0:0]                                            win_req_is_store;
  logic [0:0][31:0]                                      win_req_tmask;
  logic [0:0][31:0]                                      win_req_base;
  logic [0:0]                                            win_req_base_uniform;
  logic [0:0]                                            win_st_beat_valid;
  logic [0:0]                                            win_st_beat_ready;
  logic [0:0][TMEM_ROWS-1:0][TMEM_CELL_W-1:0]            win_st_beat_data;
  logic [0:0]                                            win_st_done_valid;
  logic [0:0]                                            win_st_done_ready;
  logic [0:0][31:0]                                      win_st_done_status;
  logic [0:0]                                            win_ld_beat_valid;
  logic [0:0]                                            win_ld_beat_ready;
  logic [0:0][TMEM_ROWS-1:0][TMEM_CELL_W-1:0]            win_ld_beat_data;

  logic                                   sub_cta_busy;
  vbw_perf_t                              sub_perf;
  vbw_trace_t                             sub_trace;

  // ---------------------------------------------------------------------------
  // In-order SMEM DMA bridge (tcu_lmem_if <-> vbw_subsystem_top.smem_rd_*)
  // ---------------------------------------------------------------------------
  logic                                   smem_tag_in_ready;
  logic                                   smem_tag_out_valid;
  logic [SMEM_TAG_W-1:0]                  smem_tag_out_bits;
  logic [SMEM_TAG_COUNT_W-1:0]            smem_tag_occ;
  logic                                   smem_tag_fifo_full;
  logic                                   smem_dma_req_fire;
  logic                                   smem_dma_rsp_fire;

  assign smem_tag_fifo_full          = (smem_tag_occ == SMEM_TAG_COUNT_W'(SMEM_TAG_DEPTH));

  assign tcu_lmem_if.req_valid       = smem_rd_req_valid && !smem_tag_fifo_full;
  assign tcu_lmem_if.req_data.rw     = 1'b0;
  assign tcu_lmem_if.req_data.addr   = LMEM_DMA_ADDR_WIDTH'(smem_rd_req_line);
  assign tcu_lmem_if.req_data.data   = '0;
  assign tcu_lmem_if.req_data.byteen = '1;
  assign tcu_lmem_if.req_data.attr   = '0;
  assign tcu_lmem_if.req_data.tag    = '0;

  assign smem_rd_req_ready           = tcu_lmem_if.req_ready && !smem_tag_fifo_full;
  assign smem_dma_req_fire           = tcu_lmem_if.req_valid && tcu_lmem_if.req_ready;

  assign smem_rd_rsp_valid           = tcu_lmem_if.rsp_valid && smem_tag_out_valid;
  assign smem_rd_rsp_data            = tcu_lmem_if.rsp_data.data;
  assign smem_rd_rsp_tag             = vbw_smem_tag_t'(smem_tag_out_bits);
  assign tcu_lmem_if.rsp_ready       = smem_rd_rsp_ready && smem_tag_out_valid;
  assign smem_dma_rsp_fire           = tcu_lmem_if.rsp_valid && tcu_lmem_if.rsp_ready;

  blackwell_fifo #(
    .WIDTH  (SMEM_TAG_W),
    .DEPTH  (SMEM_TAG_DEPTH),
    .COUNT_W(SMEM_TAG_COUNT_W)
  ) u_smem_tag_fifo (
    .clk        (clk),
    .rst_n      (rst_n),
    .in_valid   (smem_dma_req_fire),
    .in_ready   (smem_tag_in_ready),
    .in_payload (smem_rd_req_tag),
    .out_valid  (smem_tag_out_valid),
    .out_ready  (smem_dma_rsp_fire),
    .out_payload(smem_tag_out_bits),
    .occupancy  (smem_tag_occ)
  );

  // ---------------------------------------------------------------------------
  // Barrier address decoding and CTA txbar completion channel
  // ---------------------------------------------------------------------------
  logic [31:0]           barrier_id;
  logic [BAR_ADDR_W-1:0] barrier_addr;

  assign barrier_id = inst_q.rs2_data[2];
  `CONCAT(barrier_addr, barrier_id[NW_BITS-1:0], barrier_id[BAR_ID_SHIFT +: NB_BITS], NW_BITS, NB_BITS)

  assign mma_txbar_bus_if.valid        = bar_ev_valid;
  assign mma_txbar_bus_if.data.addr    = bar_ev_addr;
  assign mma_txbar_bus_if.data.is_done = 1'b1;
  assign bar_ev_ready                  = mma_txbar_bus_if.ready;

  // ---------------------------------------------------------------------------
  // CTA drain & retirement control
  // ---------------------------------------------------------------------------
  logic backend_drained;
  logic cta_retire_fire;

  assign backend_drained        = (state_q == ST_IDLE) && !sub_cta_busy && !smem_tag_out_valid;
  assign cta_retire_fire        = (blackwell_cta_retired || retire_pending_q) && backend_drained;
  assign blackwell_backend_busy = cta_active_q || sub_cta_busy || (state_q != ST_IDLE)
                                  || retire_pending_q || smem_tag_out_valid;

  // ---------------------------------------------------------------------------
  // Single-TC M32N64 Blackwell-style subsystem instance
  // ---------------------------------------------------------------------------
  vbw_subsystem_top #(
    .NUM_WIN_PORTS     (1),
    .L_ACK             (DEFAULT_L_ACK),
    .LOCAL_MEM_BYTES   (LOCAL_MEM_BYTES),
    .BAR_ADDR_W        (BAR_ADDR_W),
    .ENABLE_TEST_STALLS(1'b0)
  ) u_subsystem (
    .clk                     (clk),
    .rst_n                   (rst_n),
    .cmd_req_valid           (cmd_req_valid),
    .cmd_req_ready           (cmd_req_ready),
    .cmd_tmask0              (inst_q.tmask[0]),
    .cmd_a                   (inst_q.rs1_desc[0]),
    .cmd_b                   (inst_q.rs1_desc[1]),
    .cmd_d                   (inst_q.rs1_desc[2]),
    .cmd_flags               (inst_q.rs1_desc[3]),
    .cmd_scale_a             (inst_q.rs2_data[0]),
    .cmd_scale_b             (inst_q.rs2_data[1]),
    .cmd_rs2_reserved        (inst_q.rs2_data[3]),
    .cmd_bar_addr            (barrier_addr),
    .cmd_rsp_status          (cmd_rsp_status),
    .bar_ev_valid            (bar_ev_valid),
    .bar_ev_ready            (bar_ev_ready),
    .bar_ev_addr             (bar_ev_addr),
    .smem_rd_req_valid       (smem_rd_req_valid),
    .smem_rd_req_ready       (smem_rd_req_ready),
    .smem_rd_req_line        (smem_rd_req_line),
    .smem_rd_req_tag         (smem_rd_req_tag),
    .smem_rd_rsp_valid       (smem_rd_rsp_valid),
    .smem_rd_rsp_ready       (smem_rd_rsp_ready),
    .smem_rd_rsp_data        (smem_rd_rsp_data),
    .smem_rd_rsp_tag         (smem_rd_rsp_tag),
    .win_req_valid           (win_req_valid),
    .win_req_ready           (win_req_ready),
    .win_req_is_store        (win_req_is_store),
    .win_req_tmask           (win_req_tmask),
    .win_req_base            (win_req_base),
    .win_req_base_uniform    (win_req_base_uniform),
    .win_st_beat_valid       (win_st_beat_valid),
    .win_st_beat_ready       (win_st_beat_ready),
    .win_st_beat_data        (win_st_beat_data),
    .win_st_done_valid       (win_st_done_valid),
    .win_st_done_ready       (win_st_done_ready),
    .win_st_done_status      (win_st_done_status),
    .win_ld_beat_valid       (win_ld_beat_valid),
    .win_ld_beat_ready       (win_ld_beat_ready),
    .win_ld_beat_data        (win_ld_beat_data),
    .cta_busy_o              (sub_cta_busy),
    .perf_o                  (sub_perf),
    .perf_clear_i            (cta_retire_fire),
    .trace_o                 (sub_trace),
    .test_tmem_rd_stall_i    ('0),
    .test_tmem_rd_rsp_stall_i('0),
    .test_tmem_wr_stall_i    ('0),
    .test_tmem_wr_ack_stall_i('0)
  );

  // ---------------------------------------------------------------------------
  // Dispatch / Commit helper signals and pure Moore outputs
  // ---------------------------------------------------------------------------
  logic [NW_WIDTH-1:0] commit_wid;
  logic [3:0]          rf_beat;
  logic                rf_last;
  logic                dispatch_base_uniform;

  assign commit_wid = wis_to_wid(inst_q.wis, ISSUE_ISW_W'(0));
  assign rf_beat    = inst_q.step_m;
  assign rf_last    = (rf_beat == 4'd15);

  always_comb begin
    dispatch_base_uniform = 1'b1;
    for (int lane = 1; lane < TMEM_ROWS; lane++) begin
      if (dispatch_if.data.rs1_data[lane] != dispatch_if.data.rs1_data[0]) begin
        dispatch_base_uniform = 1'b0;
      end
    end
  end

  assign dispatch_if.ready = (state_q == ST_IDLE) && !retire_pending_q && !blackwell_cta_retired;
  assign commit_if.valid   = (state_q == ST_COMMIT);

  always_comb begin
    commit_if.data = '{
      uuid:     inst_q.uuid,
      wid:      commit_wid,
      cta_id:   inst_q.cta_id,
      sid:      inst_q.sid,
      tmask:    inst_q.tmask,
      PC:       inst_q.PC,
      wb:       inst_q.wb,
      wr_xregs: inst_q.wr_xregs,
      rd:       inst_q.rd,
      bytesel:  inst_q.bytesel,
      data:     result_q,
      sop:      inst_q.sop,
      eop:      inst_q.eop
    };
  end

  always_comb begin
    cmd_req_valid           = 1'b0;
    win_req_valid[0]        = 1'b0;
    win_req_is_store[0]     = (inst_q.op_type == INST_BLACKWELL_ST);
    win_req_tmask[0]        = inst_q.tmask;
    win_req_base[0]         = inst_q.rs1_desc[0];
    win_req_base_uniform[0] = inst_q.base_uniform;
    win_st_beat_valid[0]    = 1'b0;
    win_st_beat_data[0]     = inst_q.rs2_data;
    win_st_done_ready[0]    = 1'b0;
    win_ld_beat_ready[0]    = 1'b0;

    case (state_q)
      ST_MMA_ISSUE:   cmd_req_valid        = 1'b1;
      ST_WIN_LAUNCH:  win_req_valid[0]     = 1'b1;
      ST_WIN_LD_WAIT: win_ld_beat_ready[0] = 1'b1;
      ST_WIN_ST_FEED: win_st_beat_valid[0] = 1'b1;
      ST_WIN_ST_WAIT: win_st_done_ready[0] = 1'b1;
      default: ;
    endcase
  end

  // ---------------------------------------------------------------------------
  // Next-state logic
  // ---------------------------------------------------------------------------
  always_comb begin
    state_d          = state_q;
    inst_d           = inst_q;
    result_d         = result_q;
    cta_active_d     = cta_active_q;
    cta_owner_d      = cta_owner_q;
    retire_pending_d = retire_pending_q;

    if (cta_retire_fire) begin
      retire_pending_d = 1'b0;
      cta_active_d     = 1'b0;
    end else if (blackwell_cta_retired) begin
      retire_pending_d = 1'b1;
    end

    case (state_q)
      ST_IDLE: begin
        if (dispatch_if.valid && dispatch_if.ready) begin
          inst_d = '{
            uuid:         dispatch_if.data.uuid,
            wis:          dispatch_if.data.wis,
            cta_id:       dispatch_if.data.cta_id,
            sid:          dispatch_if.data.sid,
            tmask:        dispatch_if.data.tmask,
            PC:           dispatch_if.data.PC,
            wb:           dispatch_if.data.wb,
            wr_xregs:     dispatch_if.data.wr_xregs,
            rd:           dispatch_if.data.rd,
            bytesel:      dispatch_if.data.bytesel,
            op_type:      dispatch_if.data.op_type,
            step_m:       dispatch_if.data.op_args.tcu.step_m,
            sop:          dispatch_if.data.sop,
            eop:          dispatch_if.data.eop,
            base_uniform: dispatch_base_uniform,
            rs1_desc:     dispatch_if.data.rs1_data[3:0],
            rs2_data:     dispatch_if.data.rs2_data
          };
          result_d = '0;
          if (!cta_active_q) begin
            cta_active_d = 1'b1;
            cta_owner_d  = dispatch_if.data.cta_id;
          end

          case (dispatch_if.data.op_type)
            INST_BLACKWELL_MMA: begin
              state_d = ST_MMA_ISSUE;
            end
            INST_BLACKWELL_LD: begin
              state_d = (dispatch_if.data.op_args.tcu.step_m == 4'd0)
                        ? ST_WIN_LAUNCH : ST_WIN_LD_WAIT;
            end
            INST_BLACKWELL_ST: begin
              state_d = (dispatch_if.data.op_args.tcu.step_m == 4'd0)
                        ? ST_WIN_LAUNCH : ST_WIN_ST_FEED;
            end
            default: begin
              result_d = {TMEM_ROWS{INVALID_U32}};
              state_d  = ST_COMMIT;
            end
          endcase
        end
      end

      ST_MMA_ISSUE: begin
        if (cmd_req_ready) begin
          result_d = {TMEM_ROWS{cmd_rsp_status}};
          state_d  = ST_COMMIT;
        end
      end

      ST_WIN_LAUNCH: begin
        if (win_req_ready[0]) begin
          state_d = (inst_q.op_type == INST_BLACKWELL_ST) ? ST_WIN_ST_FEED : ST_WIN_LD_WAIT;
        end
      end

      ST_WIN_LD_WAIT: begin
        if (win_ld_beat_valid[0]) begin
          result_d = win_ld_beat_data[0];
          state_d  = ST_COMMIT;
        end
      end

      ST_WIN_ST_FEED: begin
        if (win_st_beat_ready[0]) begin
          if (rf_last) begin
            state_d = ST_WIN_ST_WAIT;
          end else begin
            result_d = '0;
            state_d  = ST_COMMIT;
          end
        end
      end

      ST_WIN_ST_WAIT: begin
        if (win_st_done_valid[0]) begin
          result_d = {TMEM_ROWS{win_st_done_status[0]}};
          state_d  = ST_COMMIT;
        end
      end

      ST_COMMIT: begin
        if (commit_if.ready) begin
          state_d = ST_IDLE;
        end
      end

      default: begin
        state_d = ST_IDLE;
      end
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q          <= ST_IDLE;
      inst_q           <= '0;
      result_q         <= '0;
      cta_active_q     <= 1'b0;
      cta_owner_q      <= '0;
      retire_pending_q <= 1'b0;
    end else begin
      state_q          <= state_d;
      inst_q           <= inst_d;
      result_q         <= result_d;
      cta_active_q     <= cta_active_d;
      cta_owner_q      <= cta_owner_d;
      retire_pending_q <= retire_pending_d;
    end
  end

  // ---------------------------------------------------------------------------
  // Vortex TCU performance counters
  // ---------------------------------------------------------------------------
`ifdef PERF_ENABLE
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      tcu_perf <= '0;
    end else begin
      if (smem_dma_req_fire) begin
        tcu_perf.lmem_reads <= tcu_perf.lmem_reads + PERF_CTR_BITS'(1);
      end
      if (cmd_req_valid && cmd_req_ready && (cmd_rsp_status == 32'd0)) begin
        tcu_perf.wgmma_instrs <= tcu_perf.wgmma_instrs + PERF_CTR_BITS'(1);
      end
      if (cmd_req_valid && !cmd_req_ready) begin
        tcu_perf.wgmma_stalls <= tcu_perf.wgmma_stalls + PERF_CTR_BITS'(1);
      end
    end
  end
`endif

  // ---------------------------------------------------------------------------
  // Simulation edge trace. All ticks use the shared rtlsim clock.
  // ---------------------------------------------------------------------------
`ifdef VX_BLACKWELL_TRACE
`ifndef SYNTHESIS
  always_ff @(posedge clk) begin
    if (rst_n) begin
      if (cmd_req_valid && cmd_req_ready)
        $display("VBW_EDGE tick=%0d event=cmd wid=%0d a=%0d b=%0d d=%0d flags=%0h bar=%0d status=%0h live=%0d",
                 $time, commit_wid, inst_q.rs1_desc[0], inst_q.rs1_desc[1], inst_q.rs1_desc[2],
                 inst_q.rs1_desc[3], barrier_addr, cmd_rsp_status, sub_trace.legal_mma_live);
      if (cmd_req_valid && !cmd_req_ready)
        $display("VBW_EDGE tick=%0d event=cmd_stall wid=%0d", $time, commit_wid);
      if (smem_dma_req_fire)
        $display("VBW_EDGE tick=%0d event=smem rec=%0d b=%0d line=%0d",
                 $time, smem_rd_req_tag.rec_id, smem_rd_req_tag.is_b, smem_rd_req_line);
      if (smem_dma_rsp_fire)
        $display("VBW_EDGE tick=%0d event=smem_rsp rec=%0d b=%0d slot=%0d",
                 $time, smem_rd_rsp_tag.rec_id, smem_rd_rsp_tag.is_b, smem_rd_rsp_tag.slot_idx);
      if (sub_trace.dot_issue_valid)
        $display("VBW_EDGE tick=%0d event=dot rec=%0d slice=%0d",
                 $time, sub_trace.dot_issue_rec, sub_trace.dot_issue_slice);
      if (|sub_trace.tmem_rd_grant_mask)
        $display("VBW_EDGE tick=%0d event=tmem_rd c=%0h a=%0h sa=%0h sb=%0h win=%0h",
                 $time, sub_trace.tc_c_rd_grant_mask, sub_trace.tc_a_rd_grant_mask,
                 sub_trace.tc_sa_rd_grant_mask, sub_trace.tc_sb_rd_grant_mask, sub_trace.win_rd_grant_mask);
      if (|sub_trace.d_wr_grant_mask)
        $display("VBW_EDGE tick=%0d event=d_write mask=%0h", $time, sub_trace.d_wr_grant_mask);
      if (|sub_trace.d_wr_ack_mask)
        $display("VBW_EDGE tick=%0d event=ack mask=%0h", $time, sub_trace.d_wr_ack_mask);
      if (sub_trace.bar_ev_fire)
        $display("VBW_EDGE tick=%0d event=bar rec=%0d addr=%0d", $time, sub_trace.bar_ev_rec, bar_ev_addr);
      if (win_req_valid[0] && win_req_ready[0])
        $display("VBW_EDGE tick=%0d event=window wid=%0d store=%0d base=%0d",
                 $time, commit_wid, win_req_is_store[0], win_req_base[0]);
      if ((win_ld_beat_valid[0] && win_ld_beat_ready[0]) || (win_st_beat_valid[0] && win_st_beat_ready[0]))
        $display("VBW_EDGE tick=%0d event=win_beat wid=%0d store=%0d beat=%0d",
                 $time, commit_wid, win_req_is_store[0], rf_beat);
    end
  end
`endif
`endif

  // ---------------------------------------------------------------------------
  // Optional per-CTA simulation metrics
  // ---------------------------------------------------------------------------
`ifdef VX_BLACKWELL_METRICS
`ifndef SYNTHESIS
  logic [31:0] cta_epoch_q;
  logic [31:0] cta_cycles_q;
  logic [31:0] mma_accepted_q;
  logic [31:0] mma_rejected_q;
  logic [31:0] dxa_issues_during_mma_q;
  logic [31:0] dxa_releases_during_mma_q;
  logic [31:0] tcu_dxa_wins_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      cta_epoch_q               <= 32'd0;
      cta_cycles_q              <= 32'd0;
      mma_accepted_q            <= 32'd0;
      mma_rejected_q            <= 32'd0;
      dxa_issues_during_mma_q   <= 32'd0;
      dxa_releases_during_mma_q <= 32'd0;
      tcu_dxa_wins_q            <= 32'd0;
    end else if (cta_retire_fire) begin
      if (cta_active_q) begin
        $display(
          "VBW_CTA epoch=%0d cta=%0d elapsed_cycles=%0d mma_ok=%0d mma_rej=%0d dot_beats=%0d active_cy=%0d no_issue_cy=%0d stall_op=%0d stall_dep=%0d stall_cred=%0d smem_a=%0d smem_b=%0d tmem_rd_c=%0d tmem_rd_a=%0d tmem_rd_sa=%0d tmem_rd_sb=%0d tmem_rd_win=%0d tmem_wr_d=%0d tmem_wr_win=%0d rw_defer=%0d dxa_iss=%0d dxa_rel=%0d tcu_dxa_wins=%0d",
          cta_epoch_q,
          cta_owner_q,
          cta_cycles_q + 32'd1,
          mma_accepted_q,
          mma_rejected_q,
          sub_perf.dot_issue_beats,
          sub_perf.active_cycles,
          sub_perf.no_issue_cycles,
          sub_perf.stall_missing_operand,
          sub_perf.stall_cross_cmd_dep,
          sub_perf.stall_no_d_credit,
          sub_perf.smem_rd_grants_a,
          sub_perf.smem_rd_grants_b,
          sub_perf.tmem_rd_grants_c,
          sub_perf.tmem_rd_grants_a,
          sub_perf.tmem_rd_grants_sa,
          sub_perf.tmem_rd_grants_sb,
          sub_perf.tmem_rd_grants_win,
          sub_perf.tmem_wr_grants_d,
          sub_perf.tmem_wr_grants_win,
          sub_perf.tmem_rw_same_word_defers,
          dxa_issues_during_mma_q,
          dxa_releases_during_mma_q,
          tcu_dxa_wins_q
        );
        cta_epoch_q <= cta_epoch_q + 32'd1;
      end
      cta_cycles_q              <= 32'd0;
      mma_accepted_q            <= 32'd0;
      mma_rejected_q            <= 32'd0;
      dxa_issues_during_mma_q   <= 32'd0;
      dxa_releases_during_mma_q <= 32'd0;
      tcu_dxa_wins_q            <= 32'd0;
    end else if (cta_active_q || (state_q == ST_IDLE && dispatch_if.valid && dispatch_if.ready)) begin
      cta_cycles_q <= cta_cycles_q + 32'd1;
      if (cmd_req_valid && cmd_req_ready) begin
        if (cmd_rsp_status == 32'd0) begin
          mma_accepted_q <= mma_accepted_q + 32'd1;
        end else begin
          mma_rejected_q <= mma_rejected_q + 32'd1;
        end
      end
      if (sub_trace.legal_mma_live) begin
        if (dxa_issue)     dxa_issues_during_mma_q   <= dxa_issues_during_mma_q + 32'd1;
        if (dxa_release)   dxa_releases_during_mma_q <= dxa_releases_during_mma_q + 32'd1;
        if (tcu_beats_dxa) tcu_dxa_wins_q            <= tcu_dxa_wins_q + 32'd1;
      end
    end
  end
`endif
`endif

  // ---------------------------------------------------------------------------
  // Explicit unused signal tie-off for clean Verilator -Wall -Wpedantic
  // ---------------------------------------------------------------------------
  logic _unused_ok;
  assign _unused_ok = &{
    1'b0,
    barrier_id,
    smem_rd_req_line,
    smem_tag_in_ready,
    tcu_lmem_if.rsp_data.tag,
    dispatch_if.data.op_args,
    dispatch_if.data.rs1_data,
    dispatch_if.data.rs3_data,
    cta_owner_q,
    sub_perf,
    sub_trace
`ifdef VX_BLACKWELL_METRICS
`ifdef SYNTHESIS
    , dxa_issue, dxa_release, tcu_beats_dxa
`endif
`endif
  };

  // ---------------------------------------------------------------------------
  // Simulation-only protocol assertions
  // ---------------------------------------------------------------------------
`ifndef SYNTHESIS
  logic                       win_burst_active_q;
  logic [3:0]                 win_burst_next_q;
  logic [INST_OP_BITS-1:0]    win_burst_op_q;
  logic [NW_WIDTH-1:0]        win_burst_wid_q;

  logic [1:0][BAR_ADDR_W-1:0] bar_fifo_q;
  logic                       bar_fifo_rd_ptr_q;
  logic                       bar_fifo_wr_ptr_q;
  logic [1:0]                 bar_fifo_count_q;
  logic                       bar_fifo_push;
  logic                       bar_fifo_pop;

  assign bar_fifo_push = cmd_req_valid && cmd_req_ready;
  assign bar_fifo_pop  = mma_txbar_bus_if.valid && mma_txbar_bus_if.ready;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      win_burst_active_q <= 1'b0;
      win_burst_next_q   <= 4'd0;
      win_burst_op_q     <= '0;
      win_burst_wid_q    <= '0;
      bar_fifo_q         <= '0;
      bar_fifo_rd_ptr_q  <= 1'b0;
      bar_fifo_wr_ptr_q  <= 1'b0;
      bar_fifo_count_q   <= 2'd0;
    end else begin
      if (smem_dma_req_fire) begin
        assert (smem_tag_in_ready)
          else $error("VX_blackwell_unit: SMEM tag FIFO pushed when not ready");
      end
      if (tcu_lmem_if.rsp_valid) begin
        assert (smem_tag_out_valid)
          else $error("VX_blackwell_unit: unsolicited tcu_lmem_if response with empty tag FIFO");
      end
      if (bar_fifo_push) begin
        assert (bar_fifo_count_q < 2'd2)
          else $error("VX_blackwell_unit: barrier FIFO overflow on MMA acceptance");
        bar_fifo_q[bar_fifo_wr_ptr_q] <= barrier_addr;
        bar_fifo_wr_ptr_q             <= ~bar_fifo_wr_ptr_q;
      end
      if (bar_fifo_pop) begin
        assert (bar_fifo_count_q != 2'd0)
          else $error("VX_blackwell_unit: barrier FIFO underflow on txbar delivery");
        assert (mma_txbar_bus_if.data.addr == bar_fifo_q[bar_fifo_rd_ptr_q])
          else $error("VX_blackwell_unit: txbar addr %0h != oldest accepted barrier %0h",
                      mma_txbar_bus_if.data.addr, bar_fifo_q[bar_fifo_rd_ptr_q]);
        bar_fifo_rd_ptr_q <= ~bar_fifo_rd_ptr_q;
      end
      case ({bar_fifo_push, bar_fifo_pop})
        2'b10:   bar_fifo_count_q <= bar_fifo_count_q + 2'd1;
        2'b01:   bar_fifo_count_q <= bar_fifo_count_q - 2'd1;
        default: bar_fifo_count_q <= bar_fifo_count_q;
      endcase
      if (cta_retire_fire) begin
        assert (!bar_ev_valid)
          else $error("VX_blackwell_unit: CTA retired with pending barrier event");
        assert (bar_fifo_count_q == 2'd0)
          else $error("VX_blackwell_unit: CTA retired with %0d pending barrier(s)", bar_fifo_count_q);
      end
      if ((state_q == ST_IDLE) && dispatch_if.valid && dispatch_if.ready) begin
        assert (!cta_active_q || (dispatch_if.data.cta_id == cta_owner_q))
          else $error("VX_blackwell_unit: interleaved CTA dispatch while backend owned by another CTA");
        assert (dispatch_if.data.op_type inside {INST_BLACKWELL_MMA, INST_BLACKWELL_LD, INST_BLACKWELL_ST})
          else $error("VX_blackwell_unit: unexpected EX_TCU op_type %0d", dispatch_if.data.op_type);

        if (dispatch_if.data.op_type inside {INST_BLACKWELL_LD, INST_BLACKWELL_ST}) begin
          if (dispatch_if.data.op_args.tcu.step_m == 4'd0) begin
            assert (!win_burst_active_q)
              else $error("VX_blackwell_unit: new window burst started before prior burst finished");
            win_burst_active_q <= 1'b1;
            win_burst_next_q   <= 4'd1;
            win_burst_op_q     <= dispatch_if.data.op_type;
            win_burst_wid_q    <= wis_to_wid(dispatch_if.data.wis, ISSUE_ISW_W'(0));
          end else begin
            assert (win_burst_active_q)
              else $error("VX_blackwell_unit: non-zero window beat without burst start");
            assert (dispatch_if.data.op_args.tcu.step_m == win_burst_next_q)
              else $error("VX_blackwell_unit: out-of-order window beat %0d (expected %0d)",
                          dispatch_if.data.op_args.tcu.step_m, win_burst_next_q);
            assert (dispatch_if.data.op_type == win_burst_op_q)
              else $error("VX_blackwell_unit: window op_type changed mid-burst");
            assert (wis_to_wid(dispatch_if.data.wis, ISSUE_ISW_W'(0)) == win_burst_wid_q)
              else $error("VX_blackwell_unit: window warp interleaved mid-burst");
            if (dispatch_if.data.op_args.tcu.step_m == 4'd15) begin
              win_burst_active_q <= 1'b0;
              win_burst_next_q   <= 4'd0;
            end else begin
              win_burst_next_q <= win_burst_next_q + 4'd1;
            end
          end
        end else begin
          assert (!win_burst_active_q)
            else $error("VX_blackwell_unit: MMA dispatched mid-window burst");
        end
      end
    end
  end
`endif
endmodule

`default_nettype wire
