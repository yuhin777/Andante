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
  output logic [3:0]         warp_waiting,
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
  output logic               freg_wr_valid,
  output logic [1:0]         freg_wr_wid,
  output logic [3:0]         freg_wr_addr,
  output logic [31:0]        freg_wr_mask,
  output logic [31:0][31:0]  freg_wr_data,
  output logic               freg_rd_en,
  output logic [1:0]         freg_rd_wid,
  output logic [3:0]         freg_rd_addr,
  input  logic [31:0][31:0]  freg_rd_data,
  output logic               dma_req_valid,
  input  logic               dma_req_ready,
  output logic [31:0]        dma_req_addr,
  input  logic               dma_rsp_valid,
  output logic               dma_rsp_ready,
  input  logic [63:0]        dma_rsp_data,
  input  logic               dma_rsp_last
);
  localparam logic [3:0] OP_STORE = 4'd0, OP_MMA = 4'd1, OP_WAIT = 4'd2, OP_READ = 4'd3,
                         OP_DXA_DESC = 4'd4, OP_DXA_ISSUE_1D = 4'd5, OP_LD16 = 4'd6,
                         OP_ST16 = 4'd7, OP_COPY = 4'd8, OP_WAIT_COPY = 4'd9,
                         OP_EXPECT = 4'd10, OP_ARRIVE = 4'd11, OP_BIND = 4'd12,
                         OP_TEST = 4'd13, OP_PHASE_WAIT = 4'd14;

  typedef enum logic [2:0] {
    IDLE,
    READ_WINDOW,
    LOAD_WINDOW,
    REJECT_LOAD_WINDOW,
    STORE_PREP,
    STORE_WINDOW,
    STORE_ACK,
    RESPONSE
  } state_e;
  typedef struct packed {
    logic        valid;
    logic [31:0] base;
    logic [1:0]  elem_log2;
    logic [9:0]  tile_lines;
    logic [16:0] total_bursts;
  } dxa_desc_t;

  state_e state_q;
  dxa_desc_t [7:0] dxa_desc_q;
  logic [TMEM_COLS-1:0] written_columns_q;
  logic [8:0] d_column, window_base_q;
  logic [1:0] window_owner_q;
  logic [31:0] err_mask_q;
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
  logic [3:0] effective_copy_tag, effective_mma_tag, warp_woke;
  logic [3:0] unused_bar_addr_hi;
  logic inline_bind_valid, inline_bind_legal, wait_parked;
  logic [2:0] inline_bind_slot;
  logic copy_start, copy_busy, copy_done, copy_write, is_copy_op;
  logic [8:0] copy_first_line, copy_write_line, copy_dst_line;
  logic [9:0] copy_active_lines, copy_num_lines;
  logic [31:0] copy_src_addr;
  logic [1023:0] copy_write_data;
  logic [9:0] copy_begin, copy_end, a_begin, b_begin, store_line;
  logic store_copy_conflict, copy_conflict, waits_for_copy, can_overlap_mma;

  logic rs1_uniform, rs2_uniform, legal, can_issue, req_fire;
  logic accumulate, is_mxfp4, a_from_tmem, a_tmem_valid, is_window;
  logic [8:0] scale_a_column, scale_b_column;
  logic [2:0] dxa_cfg_slot;
  logic [1:0] dxa_cfg_log2;
  logic [9:0] dxa_cfg_lines;
  logic [16:0] dxa_cfg_bursts;
  dxa_desc_t sel_desc;
  logic [34:0] dxa_byte_off;

  assign dxa_cfg_slot   = req_rs2[0][2:0];
  assign dxa_cfg_log2   = req_rs2[0][4:3];
  assign dxa_cfg_lines  = req_rs2[0][14:5];
  assign dxa_cfg_bursts = req_rs2[0][31:15];
  assign sel_desc       = dxa_desc_q[req_rs1[0][18:16]];
  assign dxa_byte_off   = ({3'd0, req_rs2[0]} << sel_desc.elem_log2);

  assign is_copy_op         = (req_op == OP_COPY) || (req_op == OP_DXA_ISSUE_1D);
  assign inline_bind_valid  = (req_op == OP_DXA_ISSUE_1D) && req_rs1[0][22];
  assign inline_bind_slot   = req_rs1[0][21:19];
  assign effective_copy_tag = inline_bind_valid
                            ? (inline_bind_legal ? {1'b1, inline_bind_slot} : 4'd0)
                            : issued_tag;
  assign effective_mma_tag  = issued_tag;
  assign copy_src_addr      = (req_op == OP_DXA_ISSUE_1D)
                            ? (sel_desc.base + dxa_byte_off[31:0]) : req_rs1[0];
  assign copy_dst_line      = (req_op == OP_DXA_ISSUE_1D) ? req_rs1[0][15:7] : req_rs2[0][15:7];
  assign copy_num_lines     = (req_op == OP_DXA_ISSUE_1D) ? sel_desc.tile_lines : 10'd24;

  assign accumulate = req_rs2[0][31];
  assign is_mxfp4 = req_rs2[0][30];
  assign a_from_tmem = req_rs2[0][29];
  assign d_column = req_rs1[0][24:16];
  assign scale_a_column = {req_rs2[0][26:25], req_rs1[0][31:25]};
  assign scale_b_column = req_rs2[0][24:16];

  assign copy_begin = {1'b0, copy_first_line};
  assign copy_end = copy_begin + copy_active_lines;
  assign a_begin = {1'b0, req_rs1[0][15:7]};
  assign b_begin = {1'b0, req_rs2[0][15:7]};
  assign store_line = {1'b0, req_rs1[0][15:7]};
  assign store_copy_conflict = (store_line >= copy_begin) && (store_line < copy_end);
  assign copy_conflict = ((!a_from_tmem) && (a_begin < copy_end) && (copy_begin < a_begin + 10'd8))
                      || ((b_begin < copy_end) && (copy_begin < b_begin + 10'd16));
  assign waits_for_copy = is_copy_op || (req_op == OP_WAIT_COPY)
                       || ((req_op == OP_STORE) && (store_copy_conflict || copy_write))
                       || ((req_op == OP_MMA) && copy_conflict && (legal || !effective_mma_tag[3]));

  assign a_tmem_valid = (req_rs1[0][15:0] <= 16'(TMEM_COLS - 8))
                     && (&written_columns_q[req_rs1[0][8:0] +: 8]);
  assign is_window = (req_op == OP_READ) || (req_op == OP_LD16) || (req_op == OP_ST16);
  assign is_phase = (req_op >= OP_EXPECT) && (req_op <= OP_PHASE_WAIT);
  assign queue_mma = (req_op == OP_MMA) && (legal || effective_mma_tag[3]);
  assign can_overlap_mma = is_phase || queue_mma || (req_op == OP_DXA_DESC)
                        || (legal && (req_op == OP_WAIT_COPY));
  assign rs1_uniform = (req_rs1 == {32{req_rs1[0]}});
  assign rs2_uniform = (req_rs2 == {32{req_rs2[0]}});
  assign mma_inputs_valid = (&req_mask) && rs1_uniform && rs2_uniform
                         && (!a_from_tmem || a_tmem_valid)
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
      OP_DXA_DESC:
                legal &= rs1_uniform && rs2_uniform
                                     && (req_rs1[0][5:0] == 6'd0)
                                     && (dxa_cfg_lines >= 10'd1)
                                     && (dxa_cfg_lines <= 10'd512)
                                     && (dxa_cfg_bursts >= {6'd0, dxa_cfg_lines, 1'b0})
                                     && (({1'b0, req_rs1[0]} + {10'd0, dxa_cfg_bursts, 6'd0}) <= 33'h1_0000_0000);
      OP_DXA_ISSUE_1D:
                legal &= rs1_uniform && rs2_uniform
                                     && (req_rs1[0][31:23] == 9'd0)
                                     && (req_rs1[0][6:0] == 7'd0)
                                     && sel_desc.valid
                                     && (!req_rs1[0][22] || inline_bind_legal)
                                     && (dxa_byte_off[5:0] == 6'd0)
                                     && (({2'd0, req_rs1[0][15:0]} + {1'b0, sel_desc.tile_lines, 7'd0}) <= 18'd65536)
                                     && (({1'b0, dxa_byte_off[34:6]} + {19'd0, sel_desc.tile_lines, 1'b0}) <= {13'd0, sel_desc.total_bursts});
      OP_LD16, OP_ST16:
                legal &= rs1_uniform && (req_rs1[0] <= 32'(TMEM_COLS - 16));
      OP_COPY:  legal &= rs1_uniform && rs2_uniform && (req_rs1[0][5:0] == 6'd0)
                                     && (req_rs2[0][6:0] == 7'd0)
                                     && (req_rs1[0] <= 32'hffff_f400)
                                     && (req_rs2[0] <= 32'h0000_f400);
      OP_WAIT, OP_WAIT_COPY: ;
      OP_EXPECT, OP_ARRIVE, OP_BIND, OP_TEST, OP_PHASE_WAIT:
                legal &= rs1_uniform && (req_rs1[0] < 32'd8) && ((req_op == OP_BIND) || rs2_uniform)
                                     && phase_legal;
      default:  legal = 1'b0;
    endcase
  end

  // The backend orders queued MMAs. Non-conflicting panel copies, stores, DXA
  // descriptor updates, and phase operations overlap backend execution.
  assign busy         = backend_busy || copy_busy || (state_q != IDLE) || (|warp_waiting);
  assign can_issue    = rst_n && !cta_clear && (state_q == IDLE)
                              && (!backend_busy || can_overlap_mma) && (!copy_busy || !waits_for_copy);
  assign cmd_valid    = can_issue && req_valid && queue_mma;
  assign window_valid = can_issue && req_valid && legal && is_window;
  assign req_ready    = can_issue && (!queue_mma || cmd_ready) && (!legal || !is_window || window_ready);
  assign req_fire     = req_valid && req_ready;
  assign copy_start   = req_fire && legal && is_copy_op;
  assign rsp_valid    = (state_q == RESPONSE);
  assign rsp_data     = result_q;

  assign mma_credit = (barrier_valid && barrier_ready) ? mma_tag : 4'd0;
  assign copy_credit = copy_done ? copy_tag_q
                     : ((req_fire && !legal && is_copy_op) ? effective_copy_tag : 4'd0);
  openbpu4_phases u_phase (
    .clk, .rst_n, .cta_clear, .wid(req_wid), .op(req_op), .slot(req_rs1[0][2:0]),
    .argument(req_rs2[0]), .apply_op(req_fire && legal && is_phase),
    .consume_binding(req_fire && ((req_op == OP_MMA)
                                  || (is_copy_op && (!inline_bind_valid || inline_bind_legal)))),
    .inline_bind_valid, .inline_bind_slot,
    .mma_credit, .copy_credit, .op_legal(phase_legal), .op_result(phase_result),
    .issued_tag, .inline_bind_legal, .warp_waiting, .warp_woke, .wait_parked
  );

  always_comb begin
    freg_wr_valid = 1'b0;
    freg_wr_wid   = window_owner_q;
    freg_wr_addr  = beat_q;
    freg_wr_mask  = 32'd0;
    freg_wr_data  = '0;
    if ((state_q == LOAD_WINDOW) && beat_valid) begin
      freg_wr_valid = 1'b1;
      freg_wr_mask  = 32'hffff_ffff;
      freg_wr_data  = written_columns_q[window_base_q + 9'(beat_q)] ? beat_data : '1;
    end else if (state_q == REJECT_LOAD_WINDOW) begin
      freg_wr_valid = (|err_mask_q);
      freg_wr_mask  = err_mask_q;
      freg_wr_data  = '1;
    end

    freg_rd_en   = 1'b0;
    freg_rd_wid  = window_owner_q;
    freg_rd_addr = beat_q;
    if (state_q == STORE_PREP) begin
      freg_rd_en   = 1'b1;
      freg_rd_addr = 4'd0;
    end else if (state_q == STORE_WINDOW) begin
      freg_rd_en   = 1'b1;
      freg_rd_addr = (store_beat_ready && (beat_q != 4'd15)) ? (beat_q + 4'd1) : beat_q;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      state_q           <= IDLE;
      dxa_desc_q        <= '0;
      written_columns_q <= '0;
      window_base_q     <= '0;
      window_owner_q    <= '0;
      err_mask_q        <= '0;
      copy_tag_q        <= '0;
      beat_q            <= '0;
      requested_beat_q  <= '0;
      result_q          <= '0;
    end else begin
      if (req_fire) begin
        state_q  <= RESPONSE;
        result_q <= legal ? '0 : '1;
        if (legal) begin
          case (req_op)
            OP_MMA: written_columns_q[d_column +: 64] <= '1;
            OP_COPY, OP_DXA_ISSUE_1D: copy_tag_q <= effective_copy_tag;
            OP_DXA_DESC: begin
              dxa_desc_q[dxa_cfg_slot].valid        <= 1'b1;
              dxa_desc_q[dxa_cfg_slot].base         <= req_rs1[0];
              dxa_desc_q[dxa_cfg_slot].elem_log2    <= dxa_cfg_log2;
              dxa_desc_q[dxa_cfg_slot].tile_lines   <= dxa_cfg_lines;
              dxa_desc_q[dxa_cfg_slot].total_bursts <= dxa_cfg_bursts;
            end
            OP_EXPECT, OP_ARRIVE, OP_BIND, OP_TEST, OP_PHASE_WAIT:
              result_q <= {32{phase_result}};
            OP_READ, OP_LD16, OP_ST16: begin
              window_base_q    <= req_rs1[0][8:0];
              window_owner_q   <= req_wid;
              requested_beat_q <= req_rs1[0][3:0];
              beat_q           <= 4'd0;
              case (req_op)
                OP_READ: state_q <= READ_WINDOW;
                OP_LD16: state_q <= LOAD_WINDOW;
                default: state_q <= STORE_PREP;
              endcase
            end
            default: ;
          endcase
        end else if (req_op == OP_LD16) begin
          window_owner_q <= req_wid;
          err_mask_q     <= req_mask;
          beat_q         <= 4'd0;
          state_q        <= REJECT_LOAD_WINDOW;
        end
      end else if (((state_q == READ_WINDOW) || (state_q == LOAD_WINDOW)) && beat_valid) begin
        if ((state_q == READ_WINDOW) && (beat_q == requested_beat_q)) result_q <= beat_data;
        if (beat_q == 4'd15) state_q <= RESPONSE;
        beat_q <= beat_q + 4'd1;
      end else if (state_q == REJECT_LOAD_WINDOW) begin
        if (beat_q == 4'd15) state_q <= RESPONSE;
        beat_q <= beat_q + 4'd1;
      end else if (state_q == STORE_PREP) begin
        state_q <= STORE_WINDOW;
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
    .global_base(copy_src_addr), .local_base_line(copy_dst_line),
    .num_lines(copy_num_lines),
    .busy(copy_busy), .first_line(copy_first_line), .active_lines(copy_active_lines),
    .done(copy_done),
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
                                      : {3'b0, req_rs2[0][28:0]}),
    .cmd_d                   ({23'd0, d_column}),
    .cmd_flags               ({27'd0, a_from_tmem, 2'b00, accumulate, is_mxfp4}),
    .cmd_scale_a             ({23'd0, scale_a_column}),
    .cmd_scale_b             ({23'd0, scale_b_column}),
    .cmd_rs2_reserved        ({30'd0, req_rs2[0][28:27]}),
    .cmd_bar_addr            ({4'd0, effective_mma_tag}),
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
    .win_st_beat_data        (freg_rd_data),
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

  logic _unused_ok;
  assign _unused_ok = &{1'b0, unused_bar_addr_hi, unused_perf, unused_trace,
                        warp_woke, wait_parked};

`ifndef SYNTHESIS
  // Release is a scheduler handshake only after every accepted request has retired.
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear |-> !busy);
  assert property (@(posedge clk) disable iff (!rst_n)
                   barrier_valid |-> busy && !(req_fire && !can_overlap_mma));
  assert property (@(posedge clk) disable iff (!rst_n) copy_done |-> busy && copy_write);
  assert property (@(posedge clk) disable iff (!rst_n)
                   rsp_valid && !rsp_ready |=> rsp_valid && $stable(rsp_data));
  assert property (@(posedge clk) disable iff (!rst_n)
                   freg_wr_valid |-> busy && ((state_q == LOAD_WINDOW) || (state_q == REJECT_LOAD_WINDOW)));
  assert property (@(posedge clk) disable iff (!rst_n)
                   freg_rd_en |-> busy && ((state_q == STORE_PREP) || (state_q == STORE_WINDOW)));
  assert property (@(posedge clk) disable iff (!rst_n)
                   copy_start |-> (copy_num_lines >= 10'd1) && (copy_num_lines <= 10'd512));
`endif
endmodule

`default_nettype wire
