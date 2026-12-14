module tb_direct import openbpu4_pkg::*; (
  input logic clk, rst_n, cta_clear,
  input logic cmd_valid,
  output logic cmd_ready,
  input logic [2:0] layout,
  input logic [5:0] pitch,
  input logic [15:0] base,
  input logic [8:0] footer_line,
  input logic [2:0] scale_idx,
  input logic [1:0] cmd_rec,
  input logic cmd_gen,
  input logic [3:0] live_records, live_gen,
  output logic req_valid,
  input logic req_ready,
  output logic [8:0] req_line,
  output logic [4:0] req_tag,
  input logic rsp_valid,
  output logic rsp_ready,
  input logic [4:0] rsp_tag,
  input logic [1023:0] rsp_data,
  output logic slice_valid,
  input logic slice_ready,
  output logic [1:0] slice_rec,
  output logic slice_gen,
  output logic [2:0] slice_idx,
  output logic [1023:0] slice_data,
  output logic busy
);
  mma_cmd_t cmd;
  tc_smem_rd_req_t req;
  always_comb begin
    cmd = '0;
    cmd.layout = layout;
    cmd.fmt = layout == 3'd5 ? 2'd3 : 2'd0;
    cmd.n_code = layout <= 3'd2 ? 2'd1 : 2'd2;
    cmd.pitch = pitch;
    cmd.b_offset = base;
    cmd.footer_line = footer_line;
    cmd.scale_idx = scale_idx;
  end
  assign req_line = req.line;
  assign req_tag = req.tag;
  openbpu4_direct_fetch dut (
    .tc_smem_rd_intent_o(), .tc_smem_rd_req_valid(req_valid), .tc_smem_rd_req_ready(req_ready), .tc_smem_rd_req(req),
    .tc_smem_rd_rsp_valid(rsp_valid), .tc_smem_rd_rsp_ready(rsp_ready),
    .tc_smem_rd_rsp({rsp_data, rsp_tag}), .*
  );
endmodule
