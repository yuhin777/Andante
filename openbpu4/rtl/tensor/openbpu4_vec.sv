// One admitted vector command owns the window port and all its intervals.
// The router checks descriptors, operand validity, conflicts and slot owners.
// It reserves completion space before admission and captures done_o once.
module openbpu4_vec
  import openbpu4_pkg::*;
  import openbpu4_tensor_pkg::*;
#(parameter bit FIXED_TMEM_ACK = 1'b0) (
  input logic clk, rst_n, cta_clear,
  input logic vec_cmd_valid,
  output logic vec_cmd_ready,
  input vec_cmd_t vec_cmd,
  output logic busy_o, done_o, settled_o,
  output vec_cmd_t active_o,
  output logic [4:0] flags_o,
  output logic [1:0] slot_live_o,
  output logic [1:0][2:0] slot_wid_o,

  output logic tc_smem_rd_intent_o,
  output logic tc_smem_rd_req_valid,
  input logic tc_smem_rd_req_ready,
  output tc_smem_rd_req_t tc_smem_rd_req,
  input logic tc_smem_rd_rsp_valid,
  output logic tc_smem_rd_rsp_ready,
  input tc_smem_rd_rsp_t tc_smem_rd_rsp,

  output logic [15:0] win_rd_req_valid,
  input logic [15:0] win_rd_req_ready,
  output win_rd_req_t [15:0] win_rd_req,
  input logic [15:0] win_rd_rsp_valid,
  output logic [15:0] win_rd_rsp_ready,
  input win_rd_rsp_t [15:0] win_rd_rsp,
  output logic [15:0] win_wr_req_valid,
  input logic [15:0] win_wr_req_ready,
  output win_wr_req_t [15:0] win_wr_req,
  input logic [15:0] win_wr_ack_valid,
  output logic [15:0] win_wr_ack_ready,
  input win_wr_ack_t [15:0] win_wr_ack
);
  localparam logic [2:0] MULMAX = 3'd2, PACK = 3'd3, UPDATE = 3'd4;
  localparam int LAT = 12;
  typedef logic [7:0][31:0] column_t;
  typedef struct packed {
    logic valid;
    logic [6:0] step;
  } launch_t;

  wire clear = !rst_n || cta_clear;
  wire start = vec_cmd_valid && vec_cmd_ready;
  wire mulmax = active_o.op == MULMAX;
  wire pack_bf16 = active_o.op == PACK && active_o.mode;
  wire pack_e4m3 = active_o.op == PACK && !active_o.mode;
  wire update_pair = active_o.op == UPDATE && !active_o.mode;
  logic epoch_q;
  assign vec_cmd_ready = !clear && !busy_o;
  always_ff @(posedge clk) begin
    if (clear) begin
      busy_o <= 1'b0;
      epoch_q <= 1'b0;
      slot_live_o <= '0;
      slot_wid_o <= '0;
      active_o <= '0;
    end else if (start) begin
      busy_o <= 1'b1;
      epoch_q <= !epoch_q;
      active_o <= vec_cmd;
    end else if (done_o) begin
      busy_o <= 1'b0;
      if (pack_e4m3) begin
        slot_live_o[active_o.slot] <= 1'b1;
        slot_wid_o[active_o.slot] <= active_o.wid;
      end
      if (update_pair) slot_live_o[active_o.slot] <= 1'b0;
    end
  end

  // A line contains either 16 footers, two pairs (sigma, reciprocal)
  // or four alpha vectors. Keep only the selected bytes or mailbox.
  logic [2:0] sm_sent_q;
  logic [3:0] sm_have_q;
  logic [3:0][15:0][7:0] scales_q;
  column_t coefficient_q;
  column_t [1:0] sigma_q;
  wire [2:0] sm_lines = mulmax ? 3'd4 : pack_bf16 ? 3'd0 : 3'd1;
  wire [1:0] sm_block = tc_smem_rd_rsp.tag[1:0];
  wire sm_reply = tc_smem_rd_rsp_valid && busy_o &&
                  tc_smem_rd_rsp.tag[4:2] == {2'd0,epoch_q} &&
                  {1'b0,sm_block} < sm_sent_q && !sm_have_q[sm_block];
  // The integrated fabric steers the row from local intent. Its reset
  // also suppresses all grants. Standalone clients see qualified valid.
  assign tc_smem_rd_req_valid = rst_n && tc_smem_rd_intent_o;
  assign tc_smem_rd_intent_o = busy_o && !cta_clear && sm_sent_q < sm_lines;
  assign tc_smem_rd_req.line = active_o.smem[15:7] + 9'(sm_sent_q);
  assign tc_smem_rd_req.tag = {2'd0,epoch_q,sm_sent_q[1:0]};
  assign tc_smem_rd_rsp_ready = 1'b1;

  always_ff @(posedge clk) begin
    if (clear || start) begin
      sm_sent_q <= '0;
      sm_have_q <= '0;
    end else begin
      if (tc_smem_rd_req_valid && tc_smem_rd_req_ready) sm_sent_q <= sm_sent_q + 3'd1;
      if (sm_reply) begin
        sm_have_q[sm_block] <= 1'b1;
        if (mulmax) begin
          for (int i = 0; i < 16; ++i)
            scales_q[sm_block][i] <= tc_smem_rd_rsp.data[64*i + 8*active_o.scale_idx+:8];
        end else begin
          coefficient_q <= tc_smem_rd_rsp.data[256*{active_o.smem[6],
                                         active_o.smem[5] || pack_e4m3}+:256];
          if (pack_e4m3)
            sigma_q[active_o.slot] <= tc_smem_rd_rsp.data[512*active_o.smem[6]+:256];
        end
      end
    end
  end

  // The two read slots alternate in arithmetic order. A read reserves
  // each bank on grant. Reuse starts one edge after consuming column 3.
  // UPDATE uses four blocks of X followed by four blocks of Y per chunk.
  logic [7:0] issued_q;
  logic launch;
  wire consume = launch && &issued_q[1:0];
  wire [5:0] front = issued_q[7:2];
  wire [5:0] num_reads = update_pair ? 6'd32 : 6'd16;
  logic [5:0] rd_q;
  logic [1:0][7:0] accepted_q, received_q, replies;
  logic [1:0][5:0] read_tag_q;
  logic [1:0] read_bank_q;
  logic [1:0][7:0][3:0][31:0] inputs_q;
  wire [8:0] rd_base = update_pair && rd_q[2] ? active_o.y[10:2] : active_o.x[10:2];
  wire [3:0] rd_offset = update_pair ? {rd_q[4:3],rd_q[1:0]} : rd_q[3:0];
  wire [8:0] rd_block = rd_base + 9'(rd_offset);
  wire rd_bank = rd_block[7] ^ rd_block[0];
  wire [5:0] rd_tag = {epoch_q,rd_q[4:0]};
  wire request_read = busy_o && !clear && rd_q < num_reads && rd_q < front + 6'd2;
  wire [15:0] rd_fire = win_rd_req_valid & win_rd_req_ready;
  wire [7:0] rd_grant = rd_fire[7:0] | rd_fire[15:8];
  assign win_rd_rsp_ready = '1;

  for (genvar b = 0; b < 16; ++b) begin : g_read
    assign win_rd_req_valid[b] = request_read && rd_bank == 1'(b / 8) &&
                                 !accepted_q[rd_q[0]][b % 8];
    assign win_rd_req[b] = {rd_block[8:1],rd_tag};
  end
  always_ff @(posedge clk) begin
    if (clear || start) rd_q <= '0;
    else if (request_read && (&(accepted_q[rd_q[0]] | rd_grant))) rd_q <= rd_q + 6'd1;
  end
  for (genvar s = 0; s < 2; ++s) begin : g_input
    wire grant_slot = rd_q[0] == 1'(s) && (|rd_grant);
    for (genvar r = 0; r < 8; ++r) begin : g_row
      wire [3:0] bank = {read_bank_q[s],3'(r)};
      assign replies[s][r] = win_rd_rsp_valid[bank] && accepted_q[s][r] &&
                             !received_q[s][r] && win_rd_rsp[bank].tag == read_tag_q[s];
      always_ff @(posedge clk) begin
        if (replies[s][r]) inputs_q[s][r] <= win_rd_rsp[bank].data;
      end
    end
    always_ff @(posedge clk) begin
      if (clear || start || (consume && front[0] == 1'(s))) begin
        accepted_q[s] <= '0;
        received_q[s] <= '0;
      end else begin
        if (grant_slot) begin
          accepted_q[s] <= accepted_q[s] | rd_grant;
          read_tag_q[s] <= rd_tag;
          read_bank_q[s] <= rd_bank;
        end
        received_q[s] <= received_q[s] | replies[s];
      end
    end
  end

  // One issue stream. A step names a source column. Strip the X/Y bit
  // in paired UPDATE to recover the destination column of either step.
  function automatic logic [3:0] out_block(input logic [6:0] step,
                                          input logic bf, e4, paired);
    if (bf) return {1'b0,step[5:3]};
    if (e4) return {2'd0,step[5:4]};
    return paired ? {step[6:5],step[3:2]} : step[5:2];
  endfunction
  function automatic logic [31:0] ue8m0(input logic [7:0] code);
    case (code)
      8'd0: return 32'h0040_0000;
      8'hff: return 32'h7fc0_0000;
      default: return {1'b0,code,23'd0};
    endcase
  endfunction

  logic [4:0] wr_q;
  logic [15:0] prior_valid_q;
  column_t [15:0] prior_q;
  column_t value, maximum;
  logic [7:0][4:0] lane_flags;
  logic [4:0] accrued;
  launch_t [LAT-1:0] pipe_q;
  wire launch_t wb = pack_bf16 ? pipe_q[0] : pipe_q[LAT-1];
  wire wb_prior = update_pair && !wb.step[4];
  wire write_result = wb.valid && !wb_prior;
  wire fma = update_pair && issued_q[4];
  wire [3:0] issue_block = out_block(issued_q[6:0],pack_bf16,pack_e4m3,update_pair);
  wire [3:0] result_block = out_block(wb.step,pack_bf16,pack_e4m3,update_pair);
  wire [7:0] code = scales_q[issued_q[5:4]][issued_q[3:0]];
  wire coeff_ready = pack_bf16 || sm_have_q[mulmax ? issued_q[5:4] : 2'd0];
  wire output_credit = (update_pair && !fma) || {1'b0,issue_block} < wr_q + 5'd4;
  assign launch = busy_o && !clear && front < num_reads && (&received_q[front[0]]) &&
                  coeff_ready && (!fma || prior_valid_q[issued_q[3:0]]) && output_credit;

  for (genvar r = 0; r < 8; ++r) begin : g_lane
    openbpu4_vec_lane lane (
      .clk, .clear, .valid_i(launch), .fma_i(fma), .mulmax_i(mulmax),
      .pack_bf16_i(pack_bf16), .pack_e4m3_i(pack_e4m3),
      .a_i(inputs_q[front[0]][r][issued_q[1:0]]),
      .b_i(mulmax ? ue8m0(code) : fma ? sigma_q[active_o.slot][r] : coefficient_q[r]),
      .c_i(fma ? prior_q[issued_q[3:0]][r] : 32'd0), .maximum_i(prior_q[0][r]),
      .result_o(value[r]), .maximum_o(maximum[r]), .flags_o(lane_flags[r])
    );
  end
  always_comb begin
    accrued = '0;
    for (int r = 0; r < 8; ++r) accrued = accrued | lane_flags[r];
  end
  always_ff @(posedge clk) begin
    if (clear || start) begin
      issued_q <= '0;
      pipe_q <= '0;
      prior_valid_q <= '0;
      flags_o <= '0;
      if (start && vec_cmd.op == MULMAX) prior_q[0] <= {8{vec_cmd.floor_bits}};
    end else begin
      pipe_q <= {pipe_q[LAT-2:0],launch,issued_q[6:0]};
      if (launch) begin
        issued_q <= issued_q + 8'd1;
        if (fma) prior_valid_q[issued_q[3:0]] <= 1'b0;
      end
      if (wb.valid) begin
        flags_o <= flags_o | accrued;
        if (wb_prior) begin
          prior_q[wb.step[3:0]] <= value;
          prior_valid_q[wb.step[3:0]] <= 1'b1;
        end else if (mulmax) prior_q[0] <= maximum;
      end
    end
  end

  // Launch reserves a whole 128 B block. In-order results permit one
  // completion cursor. A blocked write holds all of its data through
  // the last bank grant. The maximum remains in prior storage instead.
  // Static word boundaries give each 128-bit register one writer, even
  // when synthesis lowers indexed subwords before resolving array indices.
  logic [127:0] outputs_q [4][8];
  logic [4:0] filled_q;
  logic [7:0] sent_q;
  logic [16:0][7:0] pending_q, pending_d;
  wire block_end = pack_bf16 ? (&wb.step[2:0]) :
                   pack_e4m3 ? (&wb.step[3:0]) : (&wb.step[1:0]);
  wire [4:0] num_writes = mulmax ? 5'd17 : pack_bf16 ? 5'd8 : pack_e4m3 ? 5'd4 : 5'd16;
  wire write_max = mulmax && wr_q == 5'd16;
  wire request_write = busy_o && !clear && (wr_q < filled_q || write_max);
  wire [8:0] wr_base = active_o.op == UPDATE ? active_o.x[10:2] : active_o.y[10:2];
  wire [8:0] wr_block = write_max ? active_o.z[10:2] : wr_base + 9'(wr_q);
  wire wr_bank = wr_block[7] ^ wr_block[0];
  wire [15:0] wr_fire = win_wr_req_valid & win_wr_req_ready;
  wire [7:0] wr_grant = wr_fire[7:0] | wr_fire[15:8];
  wire wr_pop = request_write && (&(sent_q | wr_grant));
  assign win_wr_ack_ready = '1;
  // The integrated fabric accepts a subset of banks on each edge and
  // returns every granted bank exactly three edges later. The last
  // outstanding grant of the final block is also the last ACK to arrive.
  // Keep the tagged tracker for elastic peers and as a simulation oracle.
  wire tagged_done = busy_o && wr_q == num_writes && !(|pending_d);
  if (FIXED_TMEM_ACK) begin : g_fixed_ack
    logic [2:0] last_q;
    wire last_grant = wr_pop && wr_q + 5'd1 == num_writes;
    always_ff @(posedge clk) begin
      if (clear || start) last_q <= '0;
      else last_q <= {last_q[1:0], last_grant};
    end
    assign settled_o = last_q[2];
`ifndef SYNTHESIS
    always_ff @(posedge clk) if (!clear) begin
      assert (settled_o == tagged_done);
      if (settled_o) assert ((|win_wr_ack_valid) && !(|wr_fire));
    end
`endif
  end else begin : g_tagged_ack
    assign settled_o = tagged_done;
  end
  // Only the synchronous, clear-dominated valid map uses settled_o.
  // All command, slot and warp side effects use the qualified event.
  assign done_o = !clear && settled_o;

  for (genvar s = 0; s < 4; ++s) begin : g_output
    for (genvar r = 0; r < 8; ++r) begin : g_row
      always_ff @(posedge clk) if (write_result && result_block[1:0] == 2'(s)) begin
        if (pack_bf16)
          outputs_q[s][r][16*wb.step[2:0]+:16] <= value[r][15:0];
        else if (pack_e4m3)
          outputs_q[s][r][8*wb.step[3:0]+:8] <= value[r][7:0];
        else
          outputs_q[s][r][32*wb.step[1:0]+:32] <= value[r];
      end
    end
  end
  for (genvar b = 0; b < 16; ++b) begin : g_write
    assign win_wr_req_valid[b] = request_write && wr_bank == 1'(b / 8) && !sent_q[b % 8];
    assign win_wr_req[b].addr = wr_block[8:1];
    assign win_wr_req[b].tag = {epoch_q,wr_q};
    assign win_wr_req[b].data = write_max ? {96'd0,prior_q[0][b % 8]} :
                                 outputs_q[wr_q[1:0]][b % 8];
    assign win_wr_req[b].cell_en = write_max ? 4'b0001 : 4'b1111;
  end
  // Ordinal and bank select an ACK independently of the recycled data
  // slot. Include all 17 MULMAX writes, even across partial grants.
  for (genvar n = 0; n < 17; ++n) begin : g_pending
    wire bank_hi = n == 16 ? active_o.z[9] ^ active_o.z[2] :
                             wr_base[7] ^ wr_base[0] ^ 1'(n);
    for (genvar r = 0; r < 8; ++r) begin : g_row
      wire [3:0] b = {bank_hi,3'(r)};
      wire ack = win_wr_ack_valid[b] && win_wr_ack[b] == {epoch_q,5'(n)};
      assign pending_d[n][r] = (pending_q[n][r] && !ack) ||
                               (wr_q == 5'(n) && wr_grant[r]);
    end
  end
  always_ff @(posedge clk) begin
    if (clear || start) begin
      filled_q <= '0;
      wr_q <= '0;
      sent_q <= '0;
      pending_q <= '0;
    end else begin
      if (write_result && block_end) filled_q <= filled_q + 5'd1;
      if (wr_pop) wr_q <= wr_q + 5'd1;
      sent_q <= wr_pop ? '0 : sent_q | wr_grant;
      pending_q <= pending_d;
    end
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) if (!clear) begin
    if (start) begin
      assert (vec_cmd.op inside {MULMAX,PACK,UPDATE});
      if (vec_cmd.op == PACK && !vec_cmd.mode) assert (!slot_live_o[vec_cmd.slot]);
      if (vec_cmd.op == UPDATE && !vec_cmd.mode)
        assert (slot_live_o[vec_cmd.slot] && slot_wid_o[vec_cmd.slot] == vec_cmd.wid);
    end
    if (busy_o) begin
      assert (rd_q >= front && rd_q <= front + 6'd2 && rd_q <= num_reads);
      assert (wr_q <= num_writes && filled_q <= wr_q + 5'd4);
      if (write_result) assert ({1'b0,result_block} == filled_q);
      if (wb.valid && wb_prior) assert (!prior_valid_q[wb.step[3:0]]);
      if (done_o) begin
        assert (front == num_reads && rd_q == front && !wb.valid);
        assert (!(|accepted_q) && !(|received_q) && !(|prior_valid_q));
        assert (sm_sent_q == sm_lines && !(|sent_q));
      end
    end
  end
  assert property (@(posedge clk) disable iff (clear)
    tc_smem_rd_req_valid && !tc_smem_rd_req_ready |=>
    tc_smem_rd_req_valid && $stable(tc_smem_rd_req));
  for (genvar b = 0; b < 16; ++b) begin : g_hold
    assert property (@(posedge clk) disable iff (clear)
      win_rd_req_valid[b] && !win_rd_req_ready[b] |=>
      win_rd_req_valid[b] && $stable(win_rd_req[b]));
    assert property (@(posedge clk) disable iff (clear)
      win_wr_req_valid[b] && !win_wr_req_ready[b] |=>
      win_wr_req_valid[b] && $stable(win_wr_req[b]));
  end
`endif
endmodule
