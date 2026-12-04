// One CTA owns a 64 KiB operand scratchpad and 512 columns of tensor memory.
// Each accepted warp request produces one held response, including stores.
`default_nettype none

module openbpu4_tc
  import vbw_pkg::*;
(
  input  logic               clk,
  input  logic               rst_n,
  input  logic               cta_clear,
`ifdef OPENBPU4_TC_TEST_STALLS
  input  logic               test_barrier_stall,
  input  logic               test_smem_rsp_stall,
`endif
  output logic               busy,
  input  logic               req_valid,
  output logic               req_ready,
  input  logic [1:0]         req_op,
  input  logic [31:0]        req_mask,
  input  logic [31:0][31:0]  req_rs1,
  input  logic [31:0][31:0]  req_rs2,
  output logic               rsp_valid,
  input  logic               rsp_ready,
  output logic [31:0][31:0]  rsp_data
);
  localparam logic [1:0] OP_STORE = 2'd0;
  localparam logic [1:0] OP_MMA   = 2'd1;
  localparam logic [1:0] OP_WAIT  = 2'd2;
  localparam logic [1:0] OP_READ  = 2'd3;

  typedef enum logic [1:0] {IDLE, READ_WINDOW, RESPONSE} state_e;
  state_e state_q;
  // Every MMA writes 16 aligned groups of four complete columns.
  logic [TMEM_COLS/4-1:0] written_groups_q;
  logic [8:0] d_column;
  logic [6:0] d_group;
  logic [3:0] requested_beat_q, beat_q;
  logic [31:0][31:0] result_q;

  logic backend_busy, barrier_valid, barrier_ready;
  logic cmd_valid, cmd_ready;
  logic [31:0] cmd_status;
  logic window_valid, window_ready, beat_valid;
  logic [31:0][31:0] beat_data;

  logic rs1_uniform, rs2_uniform, legal, can_issue, req_fire;
  logic accumulate;
  assign accumulate = req_rs2[0][31];
  assign d_column = req_rs1[0][24:16];
  assign d_group = d_column[8:2];
  assign rs1_uniform = (req_rs1 == {32{req_rs1[0]}});
  assign rs2_uniform = (req_rs2 == {32{req_rs2[0]}});
  always_comb begin
    legal = &req_mask;
    case (req_op)
      OP_STORE: legal &= rs1_uniform && (req_rs1[0][31:16] == 16'd0)
                                     && (req_rs1[0][6:0] == 7'd0);
      OP_MMA:   legal &= rs1_uniform && rs2_uniform && (cmd_status == 32'd0)
                                     && (!accumulate || (&written_groups_q[d_group +: 16]));
      OP_READ:  legal &= rs1_uniform && (req_rs1[0] < 32'(TMEM_COLS))
                                     && written_groups_q[req_rs1[0][8:2]];
      OP_WAIT:  ;
      default:  legal = 1'b0;
    endcase
  end

  // The backend orders queued MMA accesses to D. STORE, READ and WAIT observe
  // all prior MMA completions, including a barrier event held under backpressure.
  assign busy         = backend_busy || (state_q != IDLE);
  assign can_issue    = rst_n && !cta_clear && (state_q == IDLE)
                              && (!backend_busy || (legal && (req_op == OP_MMA)));
  assign cmd_valid    = can_issue && req_valid && legal && (req_op == OP_MMA);
  assign window_valid = can_issue && req_valid && legal && (req_op == OP_READ);
  assign req_ready    = can_issue && (!legal || (req_op != OP_MMA) || cmd_ready)
                                  && (!legal || (req_op != OP_READ) || window_ready);
  assign req_fire     = req_valid && req_ready;
  assign rsp_valid    = (state_q == RESPONSE);
  assign rsp_data     = result_q;

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      state_q           <= IDLE;
      written_groups_q  <= '0;
      beat_q            <= '0;
      requested_beat_q  <= '0;
    end else begin
      if (req_fire) begin
        if (legal && (req_op == OP_MMA)) written_groups_q[d_group +: 16] <= '1;
        if (legal && (req_op == OP_READ)) begin
          requested_beat_q <= req_rs1[0][3:0];
          beat_q <= '0;
          state_q <= READ_WINDOW;
        end else begin
          result_q <= legal ? '0 : '1;
          state_q <= RESPONSE;
        end
      end else if ((state_q == READ_WINDOW) && beat_valid) begin
        if (beat_q == requested_beat_q) result_q <= beat_data;
        if (beat_q == 4'd15) state_q <= RESPONSE;
        beat_q <= beat_q + 4'd1;
      end else if (rsp_valid && rsp_ready) begin
        state_q <= IDLE;
      end
    end
  end

  // The SRAM read register and its tag form one elastic response slot.
  logic smem_req_valid, smem_req_ready, smem_read;
  logic [8:0] smem_req_line;
  vbw_smem_tag_t smem_req_tag, smem_rsp_tag_q;
  logic smem_rsp_valid_q, smem_rsp_ready;
  logic [1023:0] smem_rsp_data;

  logic smem_rsp_enable, smem_rsp_valid;
`ifdef OPENBPU4_TC_TEST_STALLS
  assign barrier_ready = !test_barrier_stall;
  assign smem_rsp_enable = !test_smem_rsp_stall;
`else
  assign barrier_ready = 1'b1;
  assign smem_rsp_enable = 1'b1;
`endif
  assign smem_rsp_valid = smem_rsp_valid_q && smem_rsp_enable;
  assign smem_req_ready = !smem_rsp_valid_q || (smem_rsp_enable && smem_rsp_ready);
  assign smem_read = smem_req_valid && smem_req_ready;
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      smem_rsp_valid_q <= 1'b0;
    end else if (smem_req_ready) begin
      smem_rsp_valid_q <= smem_req_valid;
      if (smem_read) smem_rsp_tag_q <= smem_req_tag;
    end
  end

  logic [1023:0] scratchpad [512];
  always_ff @(posedge clk) begin
    if (smem_read) smem_rsp_data <= scratchpad[smem_req_line];
    if (req_fire && legal && (req_op == OP_STORE))
      scratchpad[req_rs1[0][15:7]] <= req_rs2;
  end

  logic [7:0] unused_bar_addr;
  logic unused_st_beat_ready, unused_st_done_valid;
  logic [31:0] unused_st_status;
  vbw_perf_t unused_perf;
  vbw_trace_t unused_trace;

  vbw_subsystem_top #(.NUM_WIN_PORTS(1), .LOCAL_MEM_BYTES(65536)) u_backend (
    .clk,
    .rst_n,
    .cmd_req_valid           (cmd_valid),
    .cmd_req_ready           (cmd_ready),
    .cmd_tmask0              (1'b1),
    .cmd_a                   ({req_rs1[0][31:25], 9'b0, req_rs1[0][15:0]}),
    .cmd_b                   ({1'b0, req_rs2[0][30:0]}),
    .cmd_d                   ({23'd0, d_column}),
    .cmd_flags               ({30'd0, accumulate, 1'b0}),
    .cmd_scale_a             (32'd0),
    .cmd_scale_b             (32'd0),
    .cmd_rs2_reserved        (32'd0),
    .cmd_bar_addr            ('0),
    .cmd_rsp_status          (cmd_status),
    .bar_ev_valid            (barrier_valid),
    .bar_ev_ready            (barrier_ready),
    .bar_ev_addr             (unused_bar_addr),
    .smem_rd_req_valid       (smem_req_valid),
    .smem_rd_req_ready       (smem_req_ready),
    .smem_rd_req_line        (smem_req_line),
    .smem_rd_req_tag         (smem_req_tag),
    .smem_rd_rsp_valid       (smem_rsp_valid),
    .smem_rd_rsp_ready       (smem_rsp_ready),
    .smem_rd_rsp_data        (smem_rsp_data),
    .smem_rd_rsp_tag         (smem_rsp_tag_q),
    .win_req_valid           (window_valid),
    .win_req_ready           (window_ready),
    .win_req_is_store        (1'b0),
    .win_req_tmask           (32'hffff_ffff),
    .win_req_base            ({23'd0, req_rs1[0][8:4], 4'd0}),
    .win_req_base_uniform    (1'b1),
    .win_st_beat_valid       (1'b0),
    .win_st_beat_ready       (unused_st_beat_ready),
    .win_st_beat_data        ('0),
    .win_st_done_valid       (unused_st_done_valid),
    .win_st_done_ready       (1'b1),
    .win_st_done_status      (unused_st_status),
    .win_ld_beat_valid       (beat_valid),
    .win_ld_beat_ready       (state_q == READ_WINDOW),
    .win_ld_beat_data        (beat_data),
    .cta_busy_o              (backend_busy),
    .perf_o                  (unused_perf),
    .perf_clear_i            (cta_clear),
    .trace_o                 (unused_trace),
    .test_tmem_rd_stall_i    ('0),
    .test_tmem_rd_rsp_stall_i('0),
    .test_tmem_wr_stall_i    ('0),
    .test_tmem_wr_ack_stall_i('0)
  );

`ifndef SYNTHESIS
  // Release is a scheduler handshake only after every accepted request has retired.
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear |-> !busy);
  assert property (@(posedge clk) disable iff (!rst_n)
                   barrier_valid |-> busy && !(req_fire && (req_op != OP_MMA)));
  assert property (@(posedge clk) disable iff (!rst_n)
                   rsp_valid && !rsp_ready |=> rsp_valid && $stable(rsp_data));
`endif
endmodule

`default_nettype wire
