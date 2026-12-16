// Drive the same boundary as the paired ASIC map. Only passive probes
// cross the engine hierarchy. The C++ harness samples at clk=0 before rise.
module tb_fold_engine import openbpu4_pkg::*; (
  input logic clk, rst_n, probe_i, start_i, smem_ready_i, smem_rsp_valid_i,
  input logic [511:0] descriptor, rsp_data,
  input logic rd_ready_i, rsp_valid_i, wr_ready_i, wr_retire_i,
  output logic smem_intent_o, done_o, ok_o, complete_o, busy_o, rd_valid_o,
  output logic rsp_ready_o, wr_valid_o, fault_o,
  output logic [63:0] rd_addr, wr_addr_o,
  output logic [511:0] wr_data_o,
  output logic rank_valid, rank_row,
  output logic [18:0] rank_id,
  output logic [31:0] rank_value,
  output logic [1625:0] drive,
  output logic [690:0] expected, mask,
  output logic [16:0] events
);
  wire abort_i = 1'b0, reject_i = 1'b0;
  wire [10:0] rows_i = 11'd2;
  wire [63:0] ddr_bytes_i = 64'h1000_0000;
  wire [1023:0] smem_rsp_i = {512'b0, descriptor};
  wire idx_l2_rd_rsp_t rsp_i = {3'b0, rsp_data, 1'b0};
  idx_l2_rd_req_t rd_o;
  logic [9:0] next_o;
  logic [8:0] active_tile_o;
  logic fault_row_o;
  logic [18:0] fault_id_o;
  logic [5:0] fault_head_o;
  openbpu4_fold_boundary dut (.*);

  assign rd_addr = {rd_o.line_addr, 6'b0};
  assign rank_valid = dut.engine.rank_valid;
  assign rank_row = dut.engine.rank_row;
  assign rank_id = dut.engine.rank_id;
  assign rank_value = dut.engine.rank;

  assign drive = {rst_n,abort_i,start_i,probe_i,reject_i,rows_i,ddr_bytes_i,
                  smem_ready_i,smem_rsp_valid_i,smem_rsp_i,
                  rd_ready_i,rsp_valid_i,rsp_i,wr_ready_i,wr_retire_i};
  assign expected = mask & {
    next_o,complete_o,done_o,ok_o,smem_intent_o,active_tile_o,busy_o,
    rd_valid_o,rd_o,rsp_ready_o,wr_valid_o,wr_addr_o,wr_data_o,
    fault_o,fault_row_o,fault_id_o,fault_head_o};
  assign mask = !rst_n ? '0 : {
    10'h3ff,1'b1,1'b1,done_o,1'b1,9'h1ff,1'b1,
    1'b1,{61{rd_valid_o}},1'b1,1'b1,{576{wr_valid_o}},
    1'b1,{26{fault_o}}};

  // Passive event sideband for phase and physical SRAM ownership checks.
  assign events = {
    dut.engine.group_start, dut.engine.group_done, dut.engine.release_key,
    dut.engine.issue, dut.engine.live, rank_valid,
    dut.engine.input_wait, dut.engine.select_merge,
    dut.engine.selector.append, dut.engine.selector.split,
    dut.engine.selector.read_bank, dut.engine.selector.write_bank,
    dut.engine.selector.export_live && dut.engine.selector.export_issue,
    dut.engine.word_valid && dut.engine.word_ready,
    dut.engine.q_wr, dut.engine.scale_wr, dut.engine.weight_wr};
endmodule
