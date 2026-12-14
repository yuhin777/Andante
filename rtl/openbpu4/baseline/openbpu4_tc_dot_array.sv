module openbpu4_tc_dot_array
  import openbpu4_pkg::*;
  import openbpu4_tensor_pkg::*;
#(
  parameter int unsigned DOT_P = 4,
  parameter bit ENABLE_K32 = 1'b0,
  parameter bit ENABLE_IDX = 1'b0
) (
  input logic clk,
  input logic rst_n,
  input logic cta_clear,
  input logic wide_beat_valid,
  output logic wide_beat_ready,
  input logic [274+288*DOT_P-1:0] wide_beat,
  input logic k32_beat_valid,
  output logic k32_beat_ready, block_short,
  input logic fp4_beat_valid,
  output logic fp4_beat_ready,
  input logic [289+304*DOT_P-1:0] fp4_beat,
  output logic d_slice_valid,
  input logic d_slice_ready,
  output d_slice_req_t d_slice,
  output logic empty_o, native_empty_o,
  input logic idx_fp4_beat_valid,
  output logic idx_fp4_beat_ready,
  input logic [289+304*DOT_P-1:0] idx_fp4_beat,
  output logic idx_fp4_rsp_valid,
  output logic [17+32*DOT_P-1:0] idx_fp4_rsp
);
  import blackwell_dot_pkg::*;

  typedef struct packed {
    dot_tag_t tag;
    logic fmt;
    logic [DOT_P-1:0][255:0] a;
    logic [255:0] b;
    logic [DOT_P-1:0][31:0] c;
  } dot_wide_beat_t;
  typedef struct packed {
    dot_tag_t tag;
    logic [DOT_P-1:0][255:0] a;
    logic [255:0] b;
    logic [DOT_P-1:0][15:0] sa;
    logic [15:0] sb;
    logic [DOT_P-1:0][31:0] c;
  } dot_fp4_beat_t;

  dot_wide_beat_t w;
  dot_fp4_beat_t f;
  logic f_valid, idx_fire;
  logic [DOT_P-1:0] w_ready, f_ready, w_rsp, f_rsp;
  logic [DOT_P-1:0][31:0] w_data, f_data;
  wide_t [15:0] w_b;
  nibble_t [63:0] f_b;
  factor_t [3:0] f_sb;
  logic k32_rsp, k32_empty;
  logic [DOT_P-1:0][31:0] k32_data;
  dot_tag_t k32_tag;
  // K16 and K32 use the same packed operand bus, with disjoint enables.
  assign w = wide_beat;
  if (ENABLE_K32) begin : g_k32
    openbpu4_k32 #(.DOT_P(DOT_P)) low (
      .clk, .rst_n, .req_valid(k32_beat_valid), .req_ready(k32_beat_ready),
      .req_tag(w.tag), .a(w.a), .b(w.b), .c(w.c), .rsp_valid(k32_rsp),
      .rsp_tag(k32_tag), .d(k32_data), .block_short_o(block_short), .empty_o(k32_empty)
    );
  end else begin : g_no_k32
    assign k32_beat_ready = 1'b0;
    assign block_short = 1'b0;
    assign k32_rsp = 1'b0;
    assign k32_empty = 1'b1;
    assign k32_data = '0;
    assign k32_tag = '0;
  end
  assign f = fp4_beat_valid ? fp4_beat : idx_fp4_beat;
  assign f_valid = fp4_beat_valid || (ENABLE_IDX && idx_fp4_beat_valid);
  assign idx_fire = ENABLE_IDX && idx_fp4_beat_valid && idx_fp4_beat_ready;
  assign wide_beat_ready = &w_ready;
  assign fp4_beat_ready = &f_ready;
  assign idx_fp4_beat_ready = !fp4_beat_valid && (&f_ready);

  // A UE8M0 code of zero still means 2^-127. Preserve its true
  // exponent when aligning each group. Keep revision 1 unchanged.
  function automatic factor_t mx_scale(input logic [7:0] code);
    factor_t scale;
    scale = factor_decode(code, 1'b0);
    if (!ENABLE_IDX) begin
      scale.sig = 4'd8;
      scale.e = $signed({1'b0, code}) - 9'sd130;
    end
    return scale;
  endfunction

  // The scalar column and scale decoders fan out to every row lane.
  always_comb begin
    for (int k = 0; k < 16; k++)
      w_b[k] = wide_beat_valid ? wide_decode({16'd0, w.b[16*k+:16]}, {3'd0, ~w.fmt}, 1'b0) : '0;
    for (int k = 0; k < 64; k++)
      f_b[k] = f_valid ? nibble_decode(f.b[4*k+:4], 1'b0) : '0;
    for (int h = 0; h < 4; h++)
      f_sb[h] = f_valid ? mx_scale(f.sb[8*(h/2)+:8]) : '0;
  end

  for (genvar p = 0; p < DOT_P; p++) begin : g_lane
    wide_req_t wide_req;
    fp4_req_t fp4_req;
    always_comb begin
      wide_req.b = w_b;
      wide_req.c = w.c[p];
      wide_req.shift = 4'd0;
      fp4_req.b = f_b;
      fp4_req.c = f.c[p];
      fp4_req.sb = f_sb;
      for (int k = 0; k < 16; k++)
        wide_req.a[k] = wide_beat_valid ?
            wide_decode({16'd0, w.a[p][16*k+:16]}, {3'd0, ~w.fmt}, 1'b0) : '0;
      for (int k = 0; k < 64; k++)
        fp4_req.a[k] = f_valid ? nibble_decode(f.a[p][4*k+:4], 1'b0) : '0;
      for (int h = 0; h < 4; h++)
        fp4_req.sa[h] = f_valid ? mx_scale(f.sa[p][8*(h/2)+:8]) : '0;
    end
    blackwell_f16tf32_dot wide (
      .clk, .rst_n, .req_valid(wide_beat_valid),
      .req_ready(w_ready[p]), .req_payload(wide_req),
      .rsp_valid(w_rsp[p]), .rsp_ready(1'b1), .rsp_payload(w_data[p])
    );
    blackwell_fp4_dot #(.MX_GROUPED(!ENABLE_IDX)) fp4 (
      .clk, .rst_n, .req_valid(f_valid),
      .req_ready(f_ready[p]), .req_payload(fp4_req),
      .rsp_valid(f_rsp[p]), .rsp_ready(1'b1), .rsp_payload(f_data[p])
    );
  end

  dot_tag_t [4:0] w_tag_q, f_tag_q;
  logic [4:0] w_valid_q, f_valid_q, is_idx_q;
  // Shared dot stages and indexer tracking must survive CTA teardown.
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      w_valid_q <= '0;
      f_valid_q <= '0;
      is_idx_q <= '0;
    end else begin
      w_valid_q <= {w_valid_q[3:0], wide_beat_valid && wide_beat_ready};
      f_valid_q <= {f_valid_q[3:0], f_valid && fp4_beat_ready};
      is_idx_q <= {is_idx_q[3:0], idx_fire};
    end
    w_tag_q <= {w_tag_q[3:0], w.tag};
    f_tag_q <= {f_tag_q[3:0], f.tag};
  end
  assign idx_fp4_rsp_valid = f_rsp[0] && is_idx_q[4];
  assign idx_fp4_rsp = {f_tag_q[4], f_data};

  dot_tag_t tag;
  logic cta_rsp, assembling_q;
  logic [DOT_P-1:0][31:0] data;
  logic [7:0][3:0][31:0] asm_buf_q;
  assign cta_rsp = k32_rsp || w_rsp[0] || (f_rsp[0] && !is_idx_q[4]);
  assign tag = k32_rsp ? k32_tag : w_rsp[0] ? w_tag_q[4] : f_tag_q[4];
  assign data = k32_rsp ? k32_data : w_rsp[0] ? w_data : f_data;
  // Native retirement ignores unrelated IDX beats in the shared pipeline.
  assign native_empty_o = k32_empty && !(|w_valid_q) && !(|(f_valid_q & ~is_idx_q)) && !assembling_q;
  assign empty_o = k32_empty && !(|w_valid_q) && !(|f_valid_q) && !assembling_q;
  assign d_slice_valid = cta_rsp && tag.last_beat;
  always_comb begin
    d_slice = {tag.rec_id, tag.rg, tag.cb, tag.last_slice, asm_buf_q};
    // These cells always arrive on the last beat. Bypass directly into the FIFO.
    for (int p = 0; p < DOT_P; p++) d_slice.data[8-DOT_P+p][3] = data[p];
  end
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) assembling_q <= 1'b0;
    else if (cta_rsp) begin
      assembling_q <= !tag.last_beat;
      if (!tag.last_beat)
        for (int p = 0; p < DOT_P; p++)
          asm_buf_q[DOT_P*int'(tag.u)+p][tag.j] <= data[p];
    end
  end
`ifndef SYNTHESIS
  initial assert (DOT_P == 2 || DOT_P == 4);
  logic [4:0] idx_history_q;
  always_ff @(posedge clk) begin
    if (!rst_n) idx_history_q <= '0;
    else idx_history_q <= {idx_history_q[3:0], idx_fire};
  end
  assert property (@(posedge clk) disable iff (!rst_n)
                   idx_fp4_rsp_valid == idx_history_q[4]);
  assert property (@(posedge clk) disable iff (!rst_n)
                   idx_fire |-> !fp4_beat_valid);
  assert property (@(posedge clk) disable iff (!rst_n)
                   idx_fp4_rsp_valid && !w_rsp[0] && !k32_rsp |-> !d_slice_valid && !cta_rsp);
  assert property (@(posedge clk) disable iff (!rst_n)
                   cta_clear |-> empty_o && native_empty_o && !idx_fire);
  if (!ENABLE_IDX) begin : gen_disabled
    assert property (@(posedge clk) disable iff (!rst_n)
                     native_empty_o == empty_o && !idx_fp4_rsp_valid);
  end
  always_ff @(posedge clk) if (rst_n) begin
    assert ($onehot0({wide_beat_valid, fp4_beat_valid, k32_beat_valid}));
    assert (!block_short || !(wide_beat_valid || fp4_beat_valid));
    assert ($onehot0({w_rsp[0], f_rsp[0] && !is_idx_q[4], k32_rsp}));
    assert (wide_beat_ready && fp4_beat_ready);
    assert (w_rsp == {DOT_P{w_valid_q[4]}} && f_rsp == {DOT_P{f_valid_q[4]}});
    assert (!d_slice_valid || d_slice_ready);
  end
`endif
endmodule
