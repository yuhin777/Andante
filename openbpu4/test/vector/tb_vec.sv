// Keep packed command and bank bitfields on the SystemVerilog side.
module tb_vec
  import openbpu4_pkg::*;
  import openbpu4_tensor_pkg::*;
#(parameter bit FIXED_TMEM_ACK = 1'b0) (
  input logic clk, rst_n, cta_clear, valid,
  input logic [2:0] wid, op, scale_idx,
  input logic [10:0] x,y,z,
  input logic [15:0] smem,
  input logic mode,slot,
  input logic [31:0] floor_bits,
  output logic ready,busy,done,
  output logic [4:0] flags,
  output logic [1:0] live,
  output logic [2:0] owner [2],

  input logic sm_ready,sm_reply,
  output logic sm_valid,sm_take,
  output logic [8:0] sm_line,
  output logic [4:0] sm_tag,
  input logic [4:0] sm_rtag,
  input logic [1023:0] sm_data,

  input logic [15:0] rd_ready,rd_reply,wr_ready,wr_reply,
  output logic [15:0] rd_valid,rd_take,wr_valid,wr_take,
  input logic [5:0] rd_rtag [16],wr_rtag [16],
  input logic [127:0] rd_data [16],
  output logic [5:0] rd_tag [16],wr_tag [16],
  output logic [7:0] rd_addr [16],wr_addr [16],
  output logic [127:0] wr_data [16],
  output logic [3:0] wr_mask [16],

  output logic launch,wb,
  output logic [6:0] wb_step,
  output logic [31:0] value [8],maximum [8],
  output logic [4:0] lane_flags [8]
);
  vec_cmd_t cmd,active;
  tc_smem_rd_req_t sm_req;
  tc_smem_rd_rsp_t sm_rsp;
  win_rd_req_t [15:0] rd_req;
  win_rd_rsp_t [15:0] rd_rsp;
  win_wr_req_t [15:0] wr_req;
  win_wr_ack_t [15:0] wr_ack;
  logic [1:0][2:0] slot_wid;
  assign cmd = {wid,5'd19,op,x,y,z,smem,scale_idx,mode,slot,floor_bits};
  assign {sm_line,sm_tag} = sm_req;
  assign sm_rsp = {sm_data,sm_rtag};
  for (genvar s = 0; s < 2; ++s) assign owner[s] = slot_wid[s];
  for (genvar b = 0; b < 16; ++b) begin
    assign {rd_addr[b],rd_tag[b]} = rd_req[b];
    assign {wr_addr[b],wr_mask[b],wr_data[b],wr_tag[b]} = wr_req[b];
    assign rd_rsp[b] = {rd_data[b],rd_rtag[b]};
    assign wr_ack[b] = wr_rtag[b];
  end
  openbpu4_vec #(.FIXED_TMEM_ACK(FIXED_TMEM_ACK)) dut (
    .clk, .rst_n, .cta_clear, .vec_cmd_valid(valid), .vec_cmd_ready(ready), .vec_cmd(cmd),
    .busy_o(busy), .done_o(done), .settled_o(), .active_o(active), .flags_o(flags),
    .slot_live_o(live), .slot_wid_o(slot_wid),
    .tc_smem_rd_intent_o(), .tc_smem_rd_req_valid(sm_valid), .tc_smem_rd_req_ready(sm_ready), .tc_smem_rd_req(sm_req),
    .tc_smem_rd_rsp_valid(sm_reply), .tc_smem_rd_rsp_ready(sm_take), .tc_smem_rd_rsp(sm_rsp),
    .win_rd_req_valid(rd_valid), .win_rd_req_ready(rd_ready), .win_rd_req(rd_req),
    .win_rd_rsp_valid(rd_reply), .win_rd_rsp_ready(rd_take), .win_rd_rsp(rd_rsp),
    .win_wr_req_valid(wr_valid), .win_wr_req_ready(wr_ready), .win_wr_req(wr_req),
    .win_wr_ack_valid(wr_reply), .win_wr_ack_ready(wr_take), .win_wr_ack(wr_ack)
  );
  assign launch = dut.launch;
  assign wb = dut.wb.valid;
  assign wb_step = dut.wb.step;
  for (genvar r = 0; r < 8; ++r) begin
    assign value[r] = dut.value[r];
    assign lane_flags[r] = dut.lane_flags[r];
    assign maximum[r] = dut.maximum[r];
  end
  always_ff @(posedge clk) if (rst_n && !cta_clear && done) assert (active == cmd);
endmodule
