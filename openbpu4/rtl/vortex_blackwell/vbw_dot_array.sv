// 8x4 (32-lane) fixed 5-stage II=1 non-stalling dot array wrapping the shared
// Allegro BF16 wide dot leaves and MXFP4 dot leaves with zero R_OP pre-stage.
// A beat issued on rising edge e asserts rsp_valid after edge e+4 for
// downstream enqueue on edge e+5.

`default_nettype none

module vbw_dot_array
  import vbw_pkg::*;
  import blackwell_dot_pkg::*;
(
  input  logic                    clk,
  input  logic                    rst_n,
  input  logic                    req_valid,
  input  logic                    req_is_fp4,
  input  logic                    req_acc_en,
  input  vbw_slice_tag_t          req_tag,
  input  logic [7:0][255:0]       req_a,
  input  logic [3:0][255:0]       req_b,
  input  logic [7:0][15:0]        req_sa,
  input  logic [3:0][15:0]        req_sb,
  input  logic [7:0][3:0][31:0]   req_c,
  output logic                    rsp_valid,
  output vbw_slice_tag_t          rsp_tag,
  output logic [7:0][3:0][31:0]   rsp_d
);
  logic wide_req_valid;
  logic fp4_req_valid;
  assign wide_req_valid = req_valid && !req_is_fp4;
  assign fp4_req_valid  = req_valid && req_is_fp4;

  // Purely combinational per-row and per-column operand/scale decoders
  wide_t   [7:0][15:0] a_wide;
  wide_t   [3:0][15:0] b_wide;
  nibble_t [7:0][63:0] a_fp4;
  nibble_t [3:0][63:0] b_fp4;
  factor_t [7:0][3:0]  a_scale;
  factor_t [3:0][3:0]  b_scale;

  for (genvar gr = 0; gr < DOT_ROWS; gr++) begin : gen_dec_a
    for (genvar gk = 0; gk < 16; gk++) begin : gen_bf16
      assign a_wide[gr][gk] = wide_req_valid
          ? wide_decode({16'd0, req_a[gr][16*gk+:16]}, 4'd1, 1'b0)
          : '0;
    end
    for (genvar gn = 0; gn < 64; gn++) begin : gen_fp4
      assign a_fp4[gr][gn] = fp4_req_valid
          ? nibble_decode(req_a[gr][4*gn+:4], 1'b0)
          : '0;
    end
    assign a_scale[gr][0] = fp4_req_valid ? factor_decode(req_sa[gr][7:0],  1'b0) : '0;
    assign a_scale[gr][1] = fp4_req_valid ? factor_decode(req_sa[gr][7:0],  1'b0) : '0;
    assign a_scale[gr][2] = fp4_req_valid ? factor_decode(req_sa[gr][15:8], 1'b0) : '0;
    assign a_scale[gr][3] = fp4_req_valid ? factor_decode(req_sa[gr][15:8], 1'b0) : '0;
  end

  for (genvar gc = 0; gc < DOT_COLS; gc++) begin : gen_dec_b
    for (genvar gk = 0; gk < 16; gk++) begin : gen_bf16
      assign b_wide[gc][gk] = wide_req_valid
          ? wide_decode({16'd0, req_b[gc][16*gk+:16]}, 4'd1, 1'b0)
          : '0;
    end
    for (genvar gn = 0; gn < 64; gn++) begin : gen_fp4
      assign b_fp4[gc][gn] = fp4_req_valid
          ? nibble_decode(req_b[gc][4*gn+:4], 1'b0)
          : '0;
    end
    assign b_scale[gc][0] = fp4_req_valid ? factor_decode(req_sb[gc][7:0],  1'b0) : '0;
    assign b_scale[gc][1] = fp4_req_valid ? factor_decode(req_sb[gc][7:0],  1'b0) : '0;
    assign b_scale[gc][2] = fp4_req_valid ? factor_decode(req_sb[gc][15:8], 1'b0) : '0;
    assign b_scale[gc][3] = fp4_req_valid ? factor_decode(req_sb[gc][15:8], 1'b0) : '0;
  end

  // Shared control for the 32 BF16 wide dot lanes (5 fixed stages, never stalls)
  logic       wide_req_ready;
  logic       wide_rsp_valid;
  logic       wide_low_valid;
  logic [6:0] wide_advance;
  logic [3:0] wide_low_mode;
  logic       wide_spill_write;
  logic       wide_spill_valid;

  blackwell_fp_dot_control #(
    .HAS_WIDE  (1'b1),
    .HAS_LOW   (1'b0),
    .WIDE_SPILL(1'b0)
  ) u_wide_ctrl (
    .clk        (clk),
    .rst_n      (rst_n),
    .req_valid  (wide_req_valid),
    .req_low    (1'b0),
    .allow_spill(1'b0),
    .req_ready  (wide_req_ready),
    .wide_ready (1'b1),
    .low_ready  (1'b0),
    .wide_valid (wide_rsp_valid),
    .low_valid  (wide_low_valid),
    .advance    (wide_advance),
    .low_mode   (wide_low_mode),
    .spill_write(wide_spill_write),
    .spill_valid(wide_spill_valid)
  );

  // 32 BF16 lanes + 32 MXFP4 lanes
  logic [7:0][3:0][31:0] wide_rsp_data;
  logic [7:0][3:0][31:0] wide_low_result;
  logic [7:0][3:0]       fp4_req_ready;
  logic [7:0][3:0]       fp4_rsp_valid;
  logic [7:0][3:0][31:0] fp4_rsp_data;

  for (genvar gr = 0; gr < DOT_ROWS; gr++) begin : gen_row
    for (genvar gc = 0; gc < DOT_COLS; gc++) begin : gen_col
      logic [31:0] lane_c;
      wide_req_t   wide_req;
      fp4_req_t    fp4_req;

      assign lane_c = req_acc_en ? req_c[gr][gc] : 32'h0000_0000;

      always_comb begin
        wide_req.a     = a_wide[gr];
        wide_req.b     = b_wide[gc];
        wide_req.c     = lane_c;
        wide_req.shift = 4'd0;

        fp4_req.a      = a_fp4[gr];
        fp4_req.b      = b_fp4[gc];
        fp4_req.c      = lane_c;
        fp4_req.sa     = a_scale[gr];
        fp4_req.sb     = b_scale[gc];
      end

      blackwell_fp_dot_lane #(
        .HAS_WIDE  (1'b1),
        .HAS_LOW   (1'b0),
        .WIDE_SPILL(1'b0)
      ) u_wide_lane (
        .clk        (clk),
        .req_low    (1'b0),
        .advance    (wide_advance),
        .low_mode   (wide_low_mode),
        .spill_write(wide_spill_write),
        .spill_valid(wide_spill_valid),
        .wide_req   (wide_req),
        .low_req    ('0),
        .wide_result(wide_rsp_data[gr][gc]),
        .low_result (wide_low_result[gr][gc])
      );

      blackwell_fp4_dot u_fp4_lane (
        .clk        (clk),
        .rst_n      (rst_n),
        .req_valid  (fp4_req_valid),
        .req_ready  (fp4_req_ready[gr][gc]),
        .req_payload(fp4_req),
        .rsp_valid  (fp4_rsp_valid[gr][gc]),
        .rsp_ready  (1'b1),
        .rsp_payload(fp4_rsp_data[gr][gc])
      );
    end
  end

  // 5-stage metadata pipeline aligned to stages S0..S4 of both dot leaves
  logic           [DOT_STAGES-1:0] s_valid_q;
  logic           [DOT_STAGES-1:0] s_is_fp4_q;
  vbw_slice_tag_t [DOT_STAGES-1:0] s_tag_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      s_valid_q  <= '0;
      s_is_fp4_q <= '0;
      s_tag_q    <= '0;
    end else begin
      s_valid_q[0] <= req_valid;
      if (req_valid) begin
        s_is_fp4_q[0] <= req_is_fp4;
        s_tag_q[0]    <= req_tag;
      end
      for (int st_idx = 1; st_idx < DOT_STAGES; st_idx++) begin
        s_valid_q[st_idx] <= s_valid_q[st_idx-1];
        if (s_valid_q[st_idx-1]) begin
          s_is_fp4_q[st_idx] <= s_is_fp4_q[st_idx-1];
          s_tag_q[st_idx]    <= s_tag_q[st_idx-1];
        end
      end
    end
  end

  assign rsp_valid = s_valid_q[DOT_STAGES-1];
  assign rsp_tag   = s_tag_q[DOT_STAGES-1];

  always_comb begin
    for (int r_idx = 0; r_idx < DOT_ROWS; r_idx++) begin
      for (int c_idx = 0; c_idx < DOT_COLS; c_idx++) begin
        rsp_d[r_idx][c_idx] = s_is_fp4_q[DOT_STAGES-1]
            ? fp4_rsp_data[r_idx][c_idx]
            : wide_rsp_data[r_idx][c_idx];
      end
    end
  end

  logic _unused_ok;
  assign _unused_ok = &{
    1'b0,
    wide_req_ready,
    wide_rsp_valid,
    wide_low_valid,
    wide_low_result,
    fp4_req_ready,
    fp4_rsp_valid
  };

`ifndef SYNTHESIS
  always_ff @(posedge clk) begin
    if (rst_n) begin
      assert (wide_req_ready == 1'b1)
        else $error("vbw_dot_array: wide dot pipeline unexpectedly backpressured");
      assert (&fp4_req_ready)
        else $error("vbw_dot_array: fp4 dot pipeline unexpectedly backpressured");
      assert (!wide_low_valid)
        else $error("vbw_dot_array: unexpected low_valid in HAS_LOW=0 wide control");
      assert (wide_rsp_valid == (s_valid_q[DOT_STAGES-1] && !s_is_fp4_q[DOT_STAGES-1]))
        else $error("vbw_dot_array: wide_rsp_valid mismatch with 5-stage metadata pipeline");
      assert (fp4_rsp_valid == {DOT_LANES{s_valid_q[DOT_STAGES-1] && s_is_fp4_q[DOT_STAGES-1]}})
        else $error("vbw_dot_array: fp4_rsp_valid mismatch across 32 lanes or metadata pipeline");
    end
  end
`endif
endmodule

`default_nettype wire
