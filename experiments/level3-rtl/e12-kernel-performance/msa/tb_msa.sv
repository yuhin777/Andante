// Passive probes on the unmodified cluster. Sample together before each rising edge.
module tb_msa import openbpu4_pkg::*; #(
  parameter int unsigned NUM_CORES = 4,
  parameter int unsigned DOT_P = 4,
  parameter int unsigned L2_BYTES = 262144,
  parameter bit ENABLE_IDX = 1'b0,
  localparam int unsigned CoreW = NUM_CORES > 1 ? $clog2(NUM_CORES) : 1
) (
  input logic clk, rst_n,
  input logic launch_clear_i, core_run_en_i, preload_drained_i, preload_err_valid_i,
  input logic [63:0] preload_err_addr_i, code_buffer_i, data_buffer_i, ddr_bytes_i,
  input logic [31:0] expected_ctas_per_core_i,
  input logic [63:0] timeout_cycles_i,
  input logic iram_preload_we_i,
  input logic [11:0] iram_preload_addr_i,
  input logic [63:0] iram_preload_wdata_i,
  output idx_totals_t [NUM_CORES-1:0] idx_totals_o,
  output idx_snapshot_t [NUM_CORES-1:0] idx_snapshot_o,
  output logic [831:0] l2_idx_perf_o,
  output idx_fault_info_t idx_fault_info_o,
  output logic cluster_done_o,
  output logic [3:0] first_err_o,
  output logic [CoreW-1:0] err_core_id_o,
  output logic [63:0] err_addr_o, elapsed_cycles_o,
  output core_perf_t [NUM_CORES-1:0] perf_counters_o, per_cta_snapshot_o,
  output logic [NUM_CORES-1:0] cores_idle_o, l1d_drained_o,
  output logic [NUM_CORES-1:0][4:0] engines_idle_o,
  output logic l2_drained_o,
  output logic [31:0] l2_hit_cnt_o,
  output logic [31:0] l2_miss_cnt_o,
  output logic [31:0] l2_dxa_hit_cnt_o,
  output logic [31:0] l2_l1d_hit_cnt_o,
  output logic m_axi_arvalid,
  input logic m_axi_arready,
  output logic [3:0] m_axi_arid,
  output logic [63:0] m_axi_araddr,
  output logic [7:0] m_axi_arlen,
  output logic [2:0] m_axi_arsize,
  output logic [1:0] m_axi_arburst,
  input logic m_axi_rvalid,
  output logic m_axi_rready,
  input logic [3:0] m_axi_rid,
  input logic [511:0] m_axi_rdata,
  input logic [1:0] m_axi_rresp,
  input logic m_axi_rlast,
  output logic m_axi_awvalid,
  input logic m_axi_awready,
  output logic [3:0] m_axi_awid,
  output logic [63:0] m_axi_awaddr,
  output logic [7:0] m_axi_awlen,
  output logic [2:0] m_axi_awsize,
  output logic [1:0] m_axi_awburst,
  output logic m_axi_wvalid,
  input logic m_axi_wready,
  output logic [511:0] m_axi_wdata,
  output logic [63:0] m_axi_wstrb,
  output logic m_axi_wlast,
  input logic m_axi_bvalid,
  output logic m_axi_bready,
  input logic [3:0] m_axi_bid,
  input logic [1:0] m_axi_bresp,
  output logic [31:0] pc_o [NUM_CORES],
  output logic [31:0] event_o [NUM_CORES],
  output logic [31:0] addr_o [NUM_CORES],
  output logic [31:0] value_o [NUM_CORES],
  output logic [31:0] copy_addr_o [NUM_CORES],
  output logic [19:0] copy_o [NUM_CORES],
  output logic [31:0] rank_o [NUM_CORES],
  input logic [31:0] native_rank_pc_i,
  output logic native_rank_fire_o [NUM_CORES],
  output logic [15:0] native_rank_addr_o [NUM_CORES][8],
  output logic [31:0] native_rank_data_o [NUM_CORES][8],
  output logic [9:0] idx_o [NUM_CORES]
);
  openbpu4_cluster_top #(.NUM_CORES(NUM_CORES), .DOT_P(DOT_P),
    .L2_BYTES(L2_BYTES), .ENABLE_IDX(ENABLE_IDX)) dut (.*);
  for (genvar c = 0; c < NUM_CORES; ++c) begin : gen_monitor
    `define CPU dut.gen_core[c].core.u_simt_core
    `define ASYNC dut.gen_core[c].core.u_async_subsystem_top
    assign pc_o[c] = `CPU.pc[31:0];
    assign addr_o[c] = dut.gen_core[c].core.lsu_gmem_req.addr[0][31:0];
    assign value_o[c] = `CPU.a[0][31:0];
    assign copy_addr_o[c] = `ASYNC.dxa_issue_req.global_addr[31:0];
    assign copy_o[c] = {`ASYNC.dxa_issue_req_valid && `ASYNC.dxa_issue_req_ready,
                        `ASYNC.dxa_issue_req.smem_row, `ASYNC.dxa_issue_req.tile_lines};
    // Tag the same elastic slot as the SMEM LSU. An accepted store can coincide
    // with issue of its successor, and the executing warp can change while stalled.
    logic native_rank_q;
    always_ff @(posedge clk) begin
      if (!rst_n) native_rank_q <= 1'b0;
      else if (`CPU.mem_issue && !`CPU.global_addr)
        native_rank_q <= `CPU.wid == 3'd1 && pc_o[c] == native_rank_pc_i;
      else if (`CPU.lsu_smem_req_ready) native_rank_q <= 1'b0;
    end
    assign native_rank_fire_o[c] = native_rank_q && `CPU.lsu_smem_req_valid &&
                                   `CPU.lsu_smem_req_ready;
    always_ff @(posedge clk) if (native_rank_fire_o[c])
      assert (`CPU.lsu_smem_req.is_write && `CPU.lsu_smem_req.lane_mask == 8'hff);
    for (genvar lane = 0; lane < 8; ++lane) begin : gen_rank_lane
      assign native_rank_addr_o[c][lane] = `CPU.lsu_smem_req.addr[lane];
      assign native_rank_data_o[c][lane] = `CPU.lsu_smem_req.wdata[lane][31:0];
      always_ff @(posedge clk) if (native_rank_fire_o[c])
        assert (`CPU.lsu_smem_req.size[lane] == 2'd2);
    end
    if (ENABLE_IDX) begin : gen_events
      `define SCAN `ASYNC.gen_idx.u_idx
      assign rank_o[c] = `SCAN.select_ids.canon;
      assign idx_o[c] = {
        `SCAN.idx_start_valid, `SCAN.key_rsp, `SCAN.sel_close, `SCAN.sel_merge,
        `SCAN.wr_fire, `SCAN.idx_smem_wr_ack_valid, `SCAN.idx_arrive_valid,
        `SCAN.req_fire, `SCAN.rsp_fire,
        (`SCAN.select_ids.msa_state_q == 3'd1 && `SCAN.select_ids.msa_idx_q == 5'd0)
      };
      `undef SCAN
    end else begin : gen_native
      assign rank_o[c] = '0;
      assign idx_o[c] = '0;
    end
    assign event_o[c] = {
      7'd0, `CPU.fp_done && `CPU.fp_accept, `CPU.wb_stall,
      `CPU.exec_q && `CPU.hazard, `CPU.exec_q, `CPU.mask,
      dut.gen_core[c].core.global_store_o, `ASYNC.idx_busy,
      `ASYNC.idx_fp4_beat_valid && `ASYNC.idx_fp4_beat_ready,
      `ASYNC.wide_beat, `ASYNC.fp4_beat, !`ASYNC.dxa_drained,
      `ASYNC.win_active.busy, `ASYNC.mma_any_live, `CPU.fp_start,
      `CPU.issue, `CPU.wid
    };
    `undef CPU
    `undef ASYNC
  end
endmodule
