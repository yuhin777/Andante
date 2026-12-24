// One SMEM probe per legal first visit. The router retains the warp and rd.
// Ordinals belong to the launch, independent of the lifetime of a CTA.
module openbpu4_fold_ctrl import openbpu4_pkg::*; #(
  parameter int unsigned NUM_CORES = 2,
  parameter int unsigned HART_ID = 0
) (
  input logic clk, rst_n, abort_i,
  input logic [10:0] rows_i,
  input logic [63:0] ddr_bytes_i,
  output logic [9:0] next_o,
  output logic complete_o,
  input logic probe_i, start_i, reject_i,
  output logic done_o, ok_o,
  output logic smem_valid_o, smem_intent_o,
  input logic smem_ready_i, smem_rsp_valid_i,
  input logic [1023:0] smem_rsp_i,
  output logic [511:0] desc_o,
  output logic [8:0] active_tile_o
);
  typedef enum logic [2:0] {Idle, Read, Capture, Validate, Decision} state_t;
  state_t state_q;
  logic [9:0] accepted_q;
  logic [11:0] expected;
  logic [10:0] tiles;
  logic [1:0] required_rows;
  logic [319:0] snapshot_q;
  logic reserved_ok_q;
  logic [63:0] q_base, k_base, out_base;
  logic [31:0] pool, control, v0, v1, vmax;
  logic [16:0] groups;
  logic [26:0] q_bytes, k_bytes, out_bytes;
  logic legal;

  assign tiles = (rows_i + 11'd1) >> 1;
  assign expected = 12'(HART_ID) + (12'(accepted_q) << $clog2(NUM_CORES));
  assign complete_o = rows_i <= 11'd1024 && expected >= {1'b0,tiles};
  // Bit 9 makes the sentinel unequal to any legal nine-bit operand.
  assign next_o = complete_o || rows_i > 11'd1024 ? 10'd512 : expected[9:0];
  assign required_rows = rows_i[0] && expected + 12'd1 == {1'b0,tiles} ? 2'd1 : 2'd2;
  // Integrated SMEM selects the row before the same-edge abort veto.
  assign smem_intent_o = state_q == Read;
  assign smem_valid_o = smem_intent_o && !abort_i;
  assign done_o = state_q == Decision;
  assign desc_o = {192'd0,snapshot_q};
  assign {v1,v0,control,pool,out_base,k_base,q_base} = snapshot_q;

  function automatic logic in_range(input logic [63:0] base, input logic [26:0] size);
    return base >= DdrBase &&
           {1'b0,base} + 65'(size) <= {1'b0,DdrBase} + {1'b0,ddr_bytes_i};
  endfunction

  // Compare the original 32-bit bounds before trusting a narrowed
  // count. A full 1 Mi-token index has 65,536 groups and a 68 MiB
  // K span. K512 profiles index one candidate per four tokens.
  localparam logic [31:0] MaxKeys = 32'd1 << IdxIdBits;
  assign vmax = v1 > v0 ? v1 : v0;
  assign groups = vmax[20:4] + 17'(|vmax[3:0]);
  assign q_bytes = (control[1] ? 27'd4608 : 27'd2304) << required_rows[1];
  assign k_bytes = {groups,10'b0} + {4'd0,groups,6'b0};
  assign out_bytes = (control[0] ? 27'd8192 : 27'd2048) << required_rows[1];
  assign legal = reserved_ok_q && control[31:4] == 0 && control[3:2] == required_rows &&
                 (required_rows == 2 || v1 == 0) &&
                 vmax <= (control[0] ? MaxKeys : (MaxKeys >> 2)) &&
                 q_base[6:0] == 0 && k_base[5:0] == 0 && out_base[6:0] == 0 &&
                 in_range(out_base,out_bytes) &&
                 (vmax == 0 || (32'(groups) <= pool && in_range(q_base,q_bytes) &&
                                in_range(k_base,k_bytes)));

  always_ff @(posedge clk) begin
    if (!rst_n || abort_i) begin
      state_q <= Idle;
      accepted_q <= '0;
      active_tile_o <= '0;
      ok_o <= 1'b0;
    end else begin
      case (state_q)
        Idle: if (probe_i) state_q <= Read;
        Read: if (smem_ready_i) state_q <= Capture;
        Capture: if (smem_rsp_valid_i) begin
          snapshot_q <= smem_rsp_i[319:0];
          reserved_ok_q <= !(|smem_rsp_i[1023:320]);
          state_q <= Validate;
        end
        Validate: begin
          ok_o <= legal;
          state_q <= Decision;
        end
        Decision: if (start_i || reject_i) begin
          state_q <= Idle;
          if (start_i) begin
            accepted_q <= accepted_q + 10'd1;
            active_tile_o <= expected[8:0];
          end
        end
        default: state_q <= Idle;
      endcase
    end
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n && !abort_i) begin
    if (probe_i) assert (state_q == Idle && !next_o[9]);
    if (start_i) assert (done_o && ok_o && accepted_q < 10'd512);
    if (reject_i) assert (done_o && !ok_o);
    assert (smem_rsp_valid_i == (state_q == Capture));
  end
`endif
endmodule
