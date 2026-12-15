// A single line reader feeds two ordered 512 B stripes. A descriptor stays
// here until its last conversion lands, independently of MMA issue and ACKs.
module openbpu4_direct_fetch
  import openbpu4_pkg::*;
(
  input logic clk, rst_n, cta_clear,
  input logic cmd_valid,
  output logic cmd_ready,
  input mma_cmd_t cmd,
  input logic [1:0] cmd_rec,
  input logic cmd_gen,
  input logic [3:0] live_records, live_gen,
  output logic tc_smem_rd_intent_o,
  output logic tc_smem_rd_req_valid,
  input logic tc_smem_rd_req_ready,
  output tc_smem_rd_req_t tc_smem_rd_req,
  input logic tc_smem_rd_rsp_valid,
  output logic tc_smem_rd_rsp_ready,
  input tc_smem_rd_rsp_t tc_smem_rd_rsp,
  output logic slice_valid,
  input logic slice_ready,
  output logic [1:0] slice_rec,
  output logic slice_gen,
  output logic [2:0] slice_idx,
  output logic [3:0][255:0] slice_data,
  output logic busy
);
  localparam logic [2:0] QK_SCALE = 3'd1, QK_BF16 = 3'd2, PV_WIDEN = 3'd3,
                         PV_BF16 = 3'd4, PV_FP8 = 3'd5;

  // For magnitude m and t = max(1,exp4) + UE8M0, the exact result in BF16
  // subnormal quanta is m * 2^(t-4). The normalized biased exponent is
  // t - 7 - lz. Normal values are exact apart from overflow.
  typedef struct packed {
    logic sign, nan;
    logic [3:0] m;
    logic [8:0] t;
    logic [1:0] lz;
  } scaled_t;
  function automatic scaled_t unpack_scaled(input logic [7:0] raw, scale);
    scaled_t x;
    logic [3:0] e;
    e = raw[6:3];
    x.sign = raw[7];
    x.nan = &raw[6:0] || &scale;
    x.m = {|e, raw[2:0]};
    x.t = {1'b0, scale} + {5'b0, (e == 4'd0 ? 4'd1 : e)};
    x.lz = x.m[3] ? 2'd0 : x.m[2] ? 2'd1 : x.m[1] ? 2'd2 : 2'd3;
    return x;
  endfunction

  function automatic logic [15:0] round_scaled(input scaled_t x);
    logic [3:0] norm;
    logic [8:0] bias;
    logic [7:0] exp8;
    logic [10:0] sub;
    logic [6:0] frac;
    norm = x.m << x.lz;
    bias = 9'd7 + {7'b0, x.lz};
    exp8 = 8'(x.t - bias);
    // With t <= bias the highest nonzero bit is at most bit ten.
    sub = {7'd0, x.m} << x.t[3:0];
    frac = sub[10:4] + 7'(sub[3] && (sub[4] || (|sub[2:0])));
    if (x.nan) return 16'h7fc0;
    if (x.m == 4'd0) return {x.sign, 15'd0};
    if (x.t <= bias) return {x.sign, 8'd0, frac};
    if (x.t >= bias + 9'd255) return {x.sign, 8'hff, 7'd0};
    return {x.sign, exp8, norm[2:0], 4'd0};
  endfunction

  typedef struct packed {
    logic [1:0] rec;
    logic gen, stripe, qk, fp8;
  } owner_t;
  owner_t [1:0] owner_q;
  logic [1:0] full_q, copy_q;
  logic fill_q, drain_q;
  logic [31:0][127:0] data_q [2];

  logic active_q, gen_q, stripe_q, footer_q, issued_q;
  logic [1:0] rec_q;
  logic [2:0] layout_q, offset_q, index_q;
  logic [5:0] pitch_q;
  logic [8:0] base_q, line_q, footer_line_q;
  logic [4:0] step_q, received_q;

  logic pending_q, return_footer_q, row_valid_q, pick_valid_q, decode_valid_q, write_valid_q;
  logic [4:0] return_step_q, row_step_q, pick_step_q, decode_step_q, write_step_q;
  logic [15:0][7:0] scale_q;
  logic [7:0][127:0] row_q;
  logic [127:0] pick_q, plain_q, write_q;
  logic [7:0] picked_scale_q;
  scaled_t [7:0] decoded_q;
  logic [2:0] select_idx;

  wire enabled = rst_n && !cta_clear;
  wire qk = layout_q == QK_SCALE || layout_q == QK_BF16;
  wire dual_step = qk || layout_q == PV_WIDEN;
  wire convert = layout_q == QK_SCALE || layout_q == PV_WIDEN;
  wire alive = live_records[rec_q] && live_gen[rec_q] == gen_q;
  wire [4:0] raw_tag = {rec_q, 1'b1, gen_q, 1'b1};

  assign busy = active_q || (|full_q);
  assign cmd_ready = enabled && !active_q;
  wire accept = cmd_valid && cmd_ready;
  // A two-step return occupies the selection path on two successive edges.
  // Leave one gap between its row grants. A footer needs no selection edge.
  // The integrated fabric steers the row from local intent. Its reset
  // also suppresses all grants. Standalone clients see qualified valid.
  assign tc_smem_rd_req_valid = rst_n && tc_smem_rd_intent_o;
  assign tc_smem_rd_intent_o = !cta_clear && active_q && !full_q[fill_q] && !issued_q &&
                                !(pending_q && !return_footer_q && dual_step);
  assign tc_smem_rd_req = {footer_q ? footer_line_q : line_q, raw_tag};
  assign tc_smem_rd_rsp_ready = 1'b1;
  wire grant = tc_smem_rd_req_valid && tc_smem_rd_req_ready;
  wire capture = pending_q && tc_smem_rd_rsp_valid && tc_smem_rd_rsp.tag == raw_tag && alive;
  wire write_word = enabled && active_q && alive && write_valid_q && write_step_q == received_q;
  wire finish = write_word && (&write_step_q);
  wire copy = slice_valid && slice_ready;
  wire release_stripe = copy && (&copy_q);

  // Exactly one grant cursor. Retain the current descriptor and generation
  // through the complete pipeline. No lookahead changes a held offer.
  always_ff @(posedge clk) begin
    if (!enabled) begin
      active_q <= 1'b0;
      full_q <= '0;
      fill_q <= 1'b0;
      drain_q <= 1'b0;
      copy_q <= '0;
    end else begin
      if (accept) begin
        active_q <= 1'b1;
        rec_q <= cmd_rec;
        gen_q <= cmd_gen;
        layout_q <= cmd.layout;
        pitch_q <= cmd.pitch;
        base_q <= cmd.b_offset[15:7];
        offset_q <= cmd.b_offset[6:4];
        line_q <= cmd.b_offset[15:7];
        footer_line_q <= cmd.footer_line;
        index_q <= cmd.scale_idx;
        stripe_q <= 1'b0;
        footer_q <= cmd.layout == QK_SCALE;
        step_q <= '0;
        issued_q <= 1'b0;
        received_q <= '0;
      end
      if (grant) begin
        footer_q <= 1'b0;
        if (!footer_q) begin
          issued_q <= (&step_q[4:1]) && (dual_step || step_q[0]);
          step_q <= step_q + (dual_step ? 5'd2 : 5'd1);
          if (layout_q != PV_BF16 || step_q[0])
            line_q <= line_q + {3'd0, pitch_q};
        end
      end
      if (write_word) received_q <= received_q + 5'd1;
      if (finish) begin
        full_q[fill_q] <= 1'b1;
        owner_q[fill_q] <= {rec_q, gen_q, stripe_q, qk, layout_q == PV_FP8};
        fill_q <= !fill_q;
        active_q <= !qk && !stripe_q;
        stripe_q <= 1'b1;
        issued_q <= 1'b0;
        step_q <= '0;
        line_q <= base_q;
      end
      if (copy) copy_q <= copy_q + 2'd1;
      if (release_stripe) begin
        full_q[drain_q] <= 1'b0;
        drain_q <= !drain_q;
      end
    end
  end

  // Capture the line at g+1. Keep a QK row for two eight-element steps.
  // Rotary uses two separate grants, even when they address the same line.
  always_comb begin
    case (layout_q)
      QK_BF16: select_idx = {offset_q[2:1], row_step_q[0]};
      PV_WIDEN, PV_FP8: select_idx = {offset_q[2:1], stripe_q};
      PV_BF16: select_idx = {offset_q[2], stripe_q, row_step_q[0]};
      default: select_idx = offset_q;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!enabled) begin
      pending_q <= 1'b0;
      row_valid_q <= 1'b0;
      pick_valid_q <= 1'b0;
      decode_valid_q <= 1'b0;
      write_valid_q <= 1'b0;
    end else begin
      pending_q <= grant;
      if (grant) begin
        return_footer_q <= footer_q;
        return_step_q <= step_q;
      end
      if (capture && return_footer_q)
        for (int n = 0; n < 16; n++)
          scale_q[n] <= tc_smem_rd_rsp.data[64*n + 8*int'(index_q)+:8];

      if (capture && !return_footer_q) begin
        row_valid_q <= 1'b1;
        row_q <= tc_smem_rd_rsp.data;
        row_step_q <= return_step_q;
      end else begin
        row_valid_q <= row_valid_q && dual_step && !row_step_q[0];
        if (row_valid_q) row_step_q[0] <= 1'b1;
      end

      pick_valid_q <= row_valid_q;
      if (row_valid_q) begin
        pick_q <= row_q[select_idx];
        picked_scale_q <= layout_q == QK_SCALE ? scale_q[row_step_q[4:1]] : 8'd127;
        pick_step_q <= row_step_q;
      end
      decode_valid_q <= pick_valid_q;
      if (pick_valid_q) begin
        decode_step_q <= pick_step_q;
        if (convert) begin
          for (int k = 0; k < 8; k++)
            decoded_q[k] <= unpack_scaled(
                pick_q[64*int'(pick_step_q[0]) + 8*k+:8], picked_scale_q);
        end else plain_q <= pick_q;
      end
      write_valid_q <= decode_valid_q;
      if (decode_valid_q) begin
        write_step_q <= decode_step_q;
        if (convert) begin
          for (int k = 0; k < 8; k++)
            write_q[16*k+:16] <= round_scaled(decoded_q[k]);
        end else write_q <= plain_q;
      end
    end
  end

  // Thirty-two independently enabled 16 B words in each register buffer.
  // Drain reads only completed stripes. Slots in the MMA engine hold each
  // copied slice through its last dot, beyond release of this buffer.
  for (genvar b = 0; b < 2; b++) begin : g_buffer
    for (genvar r = 0; r < 32; r++) begin : g_word
      always_ff @(posedge clk)
        if (write_word && fill_q == 1'(b) && write_step_q == 5'(r))
          data_q[b][r] <= write_q;
    end
  end
  owner_t head;
  logic [31:0][127:0] stripe_data;
  assign head = owner_q[drain_q];
  assign stripe_data = data_q[drain_q];
  assign slice_valid = enabled && full_q[drain_q] && live_records[head.rec] &&
                       live_gen[head.rec] == head.gen;
  assign slice_rec = head.rec;
  assign slice_gen = head.gen;
  assign slice_idx = {head.stripe, copy_q};
  always_comb begin
    slice_data = '0;
    for (int n = 0; n < 4; n++) begin
      if (head.qk) begin
        for (int half = 0; half < 2; half++)
          slice_data[n][128*half+:128] = stripe_data[{copy_q, n[1:0], half[0]}];
      end else if (head.fp8) begin
        for (int k = 0; k < 32; k++)
          slice_data[n][8*k+:8] = stripe_data[k][32*int'(copy_q) + 8*n+:8];
      end else begin
        for (int k = 0; k < 16; k++)
          slice_data[n][16*k+:16] =
              stripe_data[{k[3:0], copy_q[1]}][64*int'(copy_q[0]) + 16*n+:16];
      end
    end
  end

`ifndef SYNTHESIS
  assert property (@(posedge clk) disable iff (!rst_n || cta_clear)
                   accept |-> (cmd.layout >= QK_SCALE && cmd.layout <= PV_FP8 &&
                               live_records[cmd_rec] && live_gen[cmd_rec] == cmd_gen));
  assert property (@(posedge clk) disable iff (!rst_n || cta_clear)
                   tc_smem_rd_req_valid && !tc_smem_rd_req_ready |=>
                   tc_smem_rd_req_valid && $stable(tc_smem_rd_req));
  assert property (@(posedge clk) disable iff (!rst_n || cta_clear)
                   slice_valid && !slice_ready |=>
                   slice_valid && $stable({slice_rec, slice_gen, slice_idx, slice_data}));
  always_ff @(posedge clk) if (enabled) begin
    assert (!active_q || alive);
    assert (!pending_q || capture);
    assert (!full_q[drain_q] || slice_valid);
    assert (!write_valid_q || (write_word && !full_q[fill_q]));
    assert (!(finish && release_stripe && fill_q == drain_q));
    assert (!(row_valid_q && dual_step && !row_step_q[0] && capture));
    assert (!finish || (issued_q && !pending_q && !row_valid_q &&
                        !pick_valid_q && !decode_valid_q));
  end
`endif
endmodule
