// Exercise the reducer's pair and accumulator leaf configurations in parallel.
// Lane 0 carries {MADD, Key}. Lane 1 carries the physical accumulator address.
module tb_score_fp (
  input logic clk, reset,
  input logic [1:0] launch,
  input logic [1:0][5:0] tag,
  input logic [1:0][31:0] a, b,
  input logic [31:0] c,
  output logic [1:0] due, rd_valid,
  output logic [1:0][5:0] due_tag, rd_tag,
  output logic [1:0][31:0] result, rd_data
);
  localparam int unsigned LAT = 7;
  for (genvar i = 0; i < 2; i++) begin : g_fp
    logic [LAT-1:0][5:0] tag_q;
    wire madd = (i == 0) && tag[0][4];
    VX_fma_unit_rtl #(
      .MAN_BITS(23), .EXP_BITS(8), .SUBNORM_ENABLE(1), .EXCEPT_ENABLE(1),
      .USE_DSP(1), .LATENCY(LAT)
    ) fp (
      .clk, .reset, .enable(1'b1), .mask(launch[i] && !reset),
      .op_type(i == 1 ? VX_gpu_pkg::INST_FPU_ADD :
               madd ? VX_gpu_pkg::INST_FPU_MADD : VX_gpu_pkg::INST_FPU_MUL),
      .fmt(2'b00), .frm(VX_gpu_pkg::INST_FRM_RNE),
      .dataa(a[i]), .datab(b[i]), .datac(madd ? c : 32'd0),
      .result(result[i]), .fflags()
    );

    // The leaf has no response port. Observe its actual mask pipeline so
    // a stale mask after reset cannot be hidden by the testbench's tags.
    assign due[i] = fp.mask_pipe[LAT-1];
    assign due_tag[i] = tag_q[LAT-1];
    always_ff @(posedge clk) begin
      tag_q <= {tag_q[LAT-2:0], tag[i]};
      rd_valid[i] <= !reset && due[i];
      if (!reset && due[i]) begin
        rd_tag[i] <= due_tag[i];
        rd_data[i] <= result[i];
      end
    end
  end
endmodule
