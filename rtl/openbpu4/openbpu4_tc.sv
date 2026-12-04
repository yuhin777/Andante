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
  input  logic               test_window_ack_stall,
`endif
  output logic               busy,
  input  logic               req_valid,
  output logic               req_ready,
  input  logic [3:0]         req_op,
  input  logic [1:0]         req_wid,
  input  logic [31:0]        req_mask,
  input  logic [31:0][31:0]  req_rs1,
  input  logic [31:0][31:0]  req_rs2,
  output logic               rsp_valid,
  input  logic               rsp_ready,
  output logic [31:0][31:0]  rsp_data,
  output logic               dma_req_valid,
  input  logic               dma_req_ready,
  output logic [31:0]        dma_req_addr,
  input  logic               dma_rsp_valid,
  output logic               dma_rsp_ready,
  input  logic [63:0]        dma_rsp_data,
  input  logic               dma_rsp_last
);
  localparam logic [3:0] OP_STORE = 4'd0, OP_MMA = 4'd1, OP_WAIT = 4'd2, OP_READ = 4'd3,
                         OP_SET = 4'd4, OP_GET = 4'd5, OP_LD16 = 4'd6, OP_ST16 = 4'd7,
                         OP_COPY = 4'd8, OP_WAIT_COPY = 4'd9, OP_EXPECT = 4'd10,
                         OP_ARRIVE = 4'd11, OP_BIND = 4'd12, OP_TEST = 4'd13;

  typedef enum logic [2:0] {IDLE, READ_WINDOW, LOAD_WINDOW, STORE_WINDOW, STORE_ACK, RESPONSE} state_e;
  state_e state_q;
  logic [TMEM_COLS-1:0] written_columns_q;
  logic [8:0] d_column, window_base_q;
  logic [3:0][15:0] slot_valid_q;
  logic [31:0][31:0] slots [64];
  logic [1:0] window_owner_q;
  logic [3:0] requested_beat_q, beat_q;
  logic [31:0][31:0] result_q;

  logic backend_busy, barrier_valid, barrier_ready;
  logic cmd_valid, cmd_ready;
  logic [31:0] cmd_status;
  logic window_valid, window_ready, beat_valid;
  logic store_beat_ready, store_done_valid;
  logic [31:0] store_status;
  logic [31:0][31:0] beat_data;
  logic is_phase, phase_legal, queue_mma, mma_inputs_valid;
  logic [31:0] phase_result;
  logic [3:0] issued_tag, copy_tag_q, mma_tag, mma_credit, copy_credit;
  logic [3:0] unused_bar_addr_hi;
  logic copy_start, copy_busy, copy_done, copy_write;
  logic [8:0] copy_first_line, copy_write_line;
  logic [1023:0] copy_write_data;
  logic [9:0] copy_begin, copy_end, a_begin, b_begin;
  logic copy_conflict, waits_for_copy, can_overlap_mma;
  assign copy_begin = {1'b0, copy_first_line};
  assign copy_end = copy_begin + 10'd24;
  assign a_begin = {1'b0, req_rs1[0][15:7]};
  assign b_begin = {1'b0, req_rs2[0][15:7]};
  assign copy_conflict = ((a_begin < copy_end) && (copy_begin < a_begin + 10'd8))
                      || ((b_begin < copy_end) && (copy_begin < b_begin + 10'd16));
  assign waits_for_copy = (req_op == OP_COPY) || (req_op == OP_WAIT_COPY) || (req_op == OP_STORE)
                       || ((req_op == OP_MMA) && copy_conflict && (legal || !issued_tag[3]));

  logic rs1_uniform, rs2_uniform, legal, can_issue, req_fire;
  logic accumulate, is_mxfp4, is_window, touches_only_slots;
  logic [8:0] scale_a_column, scale_b_column;
  assign accumulate = req_rs2[0][31];
  assign is_mxfp4 = req_rs2[0][30];
  assign d_column = req_rs1[0][24:16];
  assign scale_a_column = {req_rs2[0][26:25], req_rs1[0][31:25]};
  assign scale_b_column = req_rs2[0][24:16];
  assign is_window = (req_op == OP_READ) || (req_op == OP_LD16) || (req_op == OP_ST16);
  assign touches_only_slots = (req_op == OP_SET) || (req_op == OP_GET);
  assign is_phase = (req_op >= OP_EXPECT) && (req_op <= OP_TEST);
  assign queue_mma = (req_op == OP_MMA) && (legal || issued_tag[3]);
  assign can_overlap_mma = is_phase || queue_mma || (legal && (touches_only_slots || (req_op == OP_WAIT_COPY)));
  assign rs1_uniform = (req_rs1 == {32{req_rs1[0]}});
  assign rs2_uniform = (req_rs2 == {32{req_rs2[0]}});
  assign mma_inputs_valid = (&req_mask) && rs1_uniform && rs2_uniform
                         && (!is_mxfp4 || (written_columns_q[scale_a_column]
                                          && (&written_columns_q[scale_b_column +: 2])))
                         && (!accumulate || (&written_columns_q[d_column +: 64]));
  always_comb begin
    legal = &req_mask;
    case (req_op)
      OP_STORE: legal &= rs1_uniform && (req_rs1[0][31:16] == 16'd0)
                                     && (req_rs1[0][6:0] == 7'd0);
      OP_MMA:   legal &= (cmd_status == 32'd0);
      OP_READ:  legal &= rs1_uniform && (req_rs1[0] < 32'(TMEM_COLS))
                                     && written_columns_q[req_rs1[0][8:0]];
      OP_SET:   legal &= rs1_uniform && (req_rs1[0] < 32'd16);
      OP_LD16, OP_ST16:
                legal &= rs1_uniform && (req_rs1[0] <= 32'(TMEM_COLS - 16))
                                     && ((req_op != OP_ST16) || (&slot_valid_q[req_wid]));
      OP_COPY:  legal &= rs1_uniform && rs2_uniform && (req_rs1[0][5:0] == 6'd0)
                                     && (req_rs2[0][6:0] == 7'd0)
                                     && (req_rs1[0] <= 32'hffff_f400)
                                     && (req_rs2[0] <= 32'h0000_f400);
      OP_WAIT, OP_WAIT_COPY, OP_GET: ;
      OP_EXPECT, OP_ARRIVE, OP_BIND, OP_TEST:
                legal &= rs1_uniform && (req_rs1[0] < 32'd8) && ((req_op == OP_BIND) || rs2_uniform)
                                     && phase_legal;
      default:  legal = 1'b0;
    endcase
  end

  // The backend orders queued MMAs. Private window slots can be accessed
  // during MMA execution. TMEM transfers, scratchpad stores and WAIT drain first.
  assign busy         = backend_busy || copy_busy || (state_q != IDLE);
  assign can_issue    = rst_n && !cta_clear && (state_q == IDLE)
                              && (!backend_busy || can_overlap_mma) && (!copy_busy || !waits_for_copy);
  assign cmd_valid    = can_issue && req_valid && queue_mma;
  assign window_valid = can_issue && req_valid && legal && is_window;
  assign req_ready    = can_issue && (!queue_mma || cmd_ready) && (!legal || !is_window || window_ready);
  assign req_fire     = req_valid && req_ready;
  assign copy_start   = req_fire && legal && (req_op == OP_COPY);
  assign rsp_valid    = (state_q == RESPONSE);
  assign rsp_data     = result_q;

  assign mma_credit = (barrier_valid && barrier_ready) ? mma_tag : 4'd0;
  assign copy_credit = copy_done ? copy_tag_q
                     : ((req_fire && !legal && (req_op == OP_COPY)) ? issued_tag : 4'd0);
  openbpu4_phases u_phase (
    .clk, .rst_n, .cta_clear, .wid(req_wid), .op(req_op), .slot(req_rs1[0][2:0]),
    .argument(req_rs2[0]), .apply_op(req_fire && legal && is_phase),
    .consume_binding(req_fire && ((req_op == OP_MMA) || (req_op == OP_COPY))),
    .mma_credit, .copy_credit, .op_legal(phase_legal), .op_result(phase_result), .issued_tag
  );

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      state_q           <= IDLE;
      written_columns_q <= '0;
      slot_valid_q      <= '0;
      window_base_q     <= '0;
      window_owner_q    <= '0;
      copy_tag_q        <= '0;
      beat_q            <= '0;
      requested_beat_q  <= '0;
    end else begin
      if (req_fire) begin
        state_q  <= RESPONSE;
        result_q <= legal ? '0 : '1;
        if (req_op == OP_LD16) slot_valid_q[req_wid] <= '0;
        if (legal) begin
          case (req_op)
            OP_MMA: written_columns_q[d_column +: 64] <= '1;
            OP_COPY: copy_tag_q <= issued_tag;
            OP_EXPECT, OP_ARRIVE, OP_BIND, OP_TEST: result_q <= {32{phase_result}};
            OP_SET: slot_valid_q[req_wid][req_rs1[0][3:0]] <= 1'b1;
            OP_GET: begin
              for (int lane = 0; lane < 32; lane++) begin
                if ((req_rs1[lane] < 32'd16) && slot_valid_q[req_wid][req_rs1[lane][3:0]])
                  result_q[lane] <= slots[{req_wid, req_rs1[lane][3:0]}][lane];
                else result_q[lane] <= '1;
              end
            end
            OP_READ, OP_LD16, OP_ST16: begin
              window_base_q <= req_rs1[0][8:0];
              window_owner_q <= req_wid;
              requested_beat_q <= req_rs1[0][3:0];
              beat_q <= '0;
              case (req_op)
                OP_READ: state_q <= READ_WINDOW;
                OP_LD16: state_q <= LOAD_WINDOW;
                default: state_q <= STORE_WINDOW;
              endcase
            end
            default: ;
          endcase
        end
      end else if (((state_q == READ_WINDOW) || (state_q == LOAD_WINDOW)) && beat_valid) begin
        if ((state_q == READ_WINDOW) && (beat_q == requested_beat_q)) result_q <= beat_data;
        if ((state_q == LOAD_WINDOW) && (beat_q == 4'd15)) slot_valid_q[window_owner_q] <= '1;
        if (beat_q == 4'd15) state_q <= RESPONSE;
        beat_q <= beat_q + 4'd1;
      end else if ((state_q == STORE_WINDOW) && store_beat_ready) begin
        if (beat_q == 4'd15) state_q <= STORE_ACK;
        beat_q <= beat_q + 4'd1;
      end else if ((state_q == STORE_ACK) && store_done_valid) begin
        if (store_status == 32'd0) written_columns_q[window_base_q +: 16] <= '1;
        result_q <= {32{store_status}};
        state_q <= RESPONSE;
      end else if (rsp_valid && rsp_ready) begin
        state_q <= IDLE;
      end
    end
  end

  // One word bank per lane permits independently indexed GETs. Mutable slots
  // are private to this warp and stay frozen while a STORE_WINDOW is active.
  always_ff @(posedge clk) begin
    if (req_fire && legal && (req_op == OP_SET)) slots[{req_wid, req_rs1[0][3:0]}] <= req_rs2;
    if ((state_q == LOAD_WINDOW) && beat_valid)
      slots[{window_owner_q, beat_q}] <= written_columns_q[window_base_q + 9'(beat_q)] ? beat_data : '1;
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
  openbpu4_panel_copy u_copy (
    .clk, .rst_n, .cta_clear, .start(copy_start),
    .global_base(req_rs1[0]), .local_base_line(req_rs2[0][15:7]),
    .busy(copy_busy), .first_line(copy_first_line), .done(copy_done),
    .line_write(copy_write), .line_address(copy_write_line), .line_data(copy_write_data),
    .dma_req_valid, .dma_req_ready, .dma_req_addr,
    .dma_rsp_valid, .dma_rsp_ready, .dma_rsp_data, .dma_rsp_last
  );
  always_ff @(posedge clk) begin
    if (smem_read) smem_rsp_data <= scratchpad[smem_req_line];
    if (copy_write) scratchpad[copy_write_line] <= copy_write_data;
    else if (req_fire && legal && (req_op == OP_STORE))
      scratchpad[req_rs1[0][15:7]] <= req_rs2;
  end

  logic [TMEM_BANKS-1:0] ack_stall;
`ifdef OPENBPU4_TC_TEST_STALLS
  localparam bit ENABLE_STALLS = 1'b1;
  assign ack_stall = {TMEM_BANKS{test_window_ack_stall}};
`else
  localparam bit ENABLE_STALLS = 1'b0;
  assign ack_stall = '0;
`endif
  vbw_perf_t unused_perf;
  vbw_trace_t unused_trace;

  vbw_subsystem_top #(.NUM_WIN_PORTS(1), .LOCAL_MEM_BYTES(65536),
                      .ENABLE_TEST_STALLS(ENABLE_STALLS)) u_backend (
    .clk,
    .rst_n,
    .cmd_req_valid           (cmd_valid),
    .cmd_req_ready           (cmd_ready),
    .cmd_tmask0              (mma_inputs_valid),
    .cmd_a                   (is_mxfp4 ? {16'd0, req_rs1[0][15:0]}
                                      : {req_rs1[0][31:25], 9'b0, req_rs1[0][15:0]}),
    .cmd_b                   (is_mxfp4 ? {16'd0, req_rs2[0][15:0]}
                                      : {1'b0, req_rs2[0][30:0]}),
    .cmd_d                   ({23'd0, d_column}),
    .cmd_flags               ({30'd0, accumulate, is_mxfp4}),
    .cmd_scale_a             ({23'd0, scale_a_column}),
    .cmd_scale_b             ({23'd0, scale_b_column}),
    .cmd_rs2_reserved        ({29'd0, req_rs2[0][29:27]}),
    .cmd_bar_addr            ({4'd0, issued_tag}),
    .cmd_rsp_status          (cmd_status),
    .bar_ev_valid            (barrier_valid),
    .bar_ev_ready            (barrier_ready),
    .bar_ev_addr             ({unused_bar_addr_hi, mma_tag}),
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
    .win_req_is_store        (req_op == OP_ST16),
    .win_req_tmask           (32'hffff_ffff),
    .win_req_base            ((req_op == OP_READ) ? {23'd0, req_rs1[0][8:4], 4'd0} : req_rs1[0]),
    .win_req_base_uniform    (1'b1),
    .win_st_beat_valid       (state_q == STORE_WINDOW),
    .win_st_beat_ready       (store_beat_ready),
    .win_st_beat_data        (slots[{window_owner_q, beat_q}]),
    .win_st_done_valid       (store_done_valid),
    .win_st_done_ready       (state_q == STORE_ACK),
    .win_st_done_status      (store_status),
    .win_ld_beat_valid       (beat_valid),
    .win_ld_beat_ready       ((state_q == READ_WINDOW) || (state_q == LOAD_WINDOW)),
    .win_ld_beat_data        (beat_data),
    .cta_busy_o              (backend_busy),
    .perf_o                  (unused_perf),
    .perf_clear_i            (cta_clear),
    .trace_o                 (unused_trace),
    .test_tmem_rd_stall_i    ('0),
    .test_tmem_rd_rsp_stall_i('0),
    .test_tmem_wr_stall_i    ('0),
    .test_tmem_wr_ack_stall_i(ack_stall)
  );

`ifndef SYNTHESIS
  // Release is a scheduler handshake only after every accepted request has retired.
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear |-> !busy);
  assert property (@(posedge clk) disable iff (!rst_n)
                   barrier_valid |-> busy && !(req_fire && !can_overlap_mma));
  assert property (@(posedge clk) disable iff (!rst_n) copy_done |-> busy && copy_write);
  assert property (@(posedge clk) disable iff (!rst_n)
                   rsp_valid && !rsp_ready |=> rsp_valid && $stable(rsp_data));
`endif
endmodule

`default_nettype wire
