module tb_folded #(parameter bit ENABLE_FOLD = 0) (
  input wire ap_clk,
  input wire ap_rst_n,
  input wire s_axi_control_awvalid,
  output wire s_axi_control_awready,
  input wire [11:0] s_axi_control_awaddr,
  input wire s_axi_control_wvalid,
  output wire s_axi_control_wready,
  input wire [31:0] s_axi_control_wdata,
  input wire [3:0] s_axi_control_wstrb,
  output wire s_axi_control_bvalid,
  input wire s_axi_control_bready,
  output wire [1:0] s_axi_control_bresp,
  input wire s_axi_control_arvalid,
  output wire s_axi_control_arready,
  input wire [11:0] s_axi_control_araddr,
  output wire s_axi_control_rvalid,
  input wire s_axi_control_rready,
  output wire [31:0] s_axi_control_rdata,
  output wire [1:0] s_axi_control_rresp,
  output wire m_axi_gmem_arvalid,
  input wire m_axi_gmem_arready,
  output wire [3:0] m_axi_gmem_arid,
  output wire [63:0] m_axi_gmem_araddr,
  output wire [7:0] m_axi_gmem_arlen,
  output wire [2:0] m_axi_gmem_arsize,
  output wire [1:0] m_axi_gmem_arburst,
  input wire m_axi_gmem_rvalid,
  output wire m_axi_gmem_rready,
  input wire [3:0] m_axi_gmem_rid,
  input wire [511:0] m_axi_gmem_rdata,
  input wire [1:0] m_axi_gmem_rresp,
  input wire m_axi_gmem_rlast,
  output wire m_axi_gmem_awvalid,
  input wire m_axi_gmem_awready,
  output wire [3:0] m_axi_gmem_awid,
  output wire [63:0] m_axi_gmem_awaddr,
  output wire [7:0] m_axi_gmem_awlen,
  output wire [2:0] m_axi_gmem_awsize,
  output wire [1:0] m_axi_gmem_awburst,
  output wire m_axi_gmem_wvalid,
  input wire m_axi_gmem_wready,
  output wire [511:0] m_axi_gmem_wdata,
  output wire [63:0] m_axi_gmem_wstrb,
  output wire m_axi_gmem_wlast,
  input wire m_axi_gmem_bvalid,
  output wire m_axi_gmem_bready,
  input wire [3:0] m_axi_gmem_bid,
  input wire [1:0] m_axi_gmem_bresp,
  // Read-only observation ports. No probe drives any production input.
  input logic [3:0] list_line_i,
  output logic [1023:0] list_o [2],
  output logic [31:0] pc_o [2], events_o [2], copy_addr_o [2],
  output logic [19:0] copy_o [2],
  output logic [7:0] load_o [2],
  output logic [255:0] load_addr_o [2],
  output logic [31:0] rank_o [2], low_o [2], high_o [2],
  output logic [63:0] native_o [2],
  output logic [15:0] dot_o [2],
  output logic [31:0] l2_o,
  output logic [3:0] err_o,
  output logic done_o, run_o
);
  openbpu4_xrt #(.ENABLE_FOLD(ENABLE_FOLD)) dut (.*);
  `define CL dut.kernel.cluster
  `define L2 `CL.u_l2_cache
  assign done_o = dut.kernel.done;
  assign run_o = `CL.core_run_en_i && !done_o;
  assign err_o = dut.kernel.first_err;
  assign l2_o = {
    14'd0, &`L2.wr_live_q, &`L2.live_q, `L2.fill, `L2.install,
    `L2.join_miss, `L2.alloc, `L2.read_hit, `L2.wr_accept,
    `CL.fold_wr_ready, `CL.idx_rd_req_ready, `CL.l1d_wr_req_ready,
    `CL.l1d_rd_req_ready, `CL.tma_rd_req_ready
  };
  for (genvar c = 0; c < 2; ++c) begin : monitor
    `define CORE `CL.gen_core[c].core
    `define CPU `CORE.u_simt_core
    `define ASY `CORE.u_async_subsystem_top
    `define DOT `ASY.u_tensor.dots
    `define ENG `ASY.gen_fold.engine
    logic [9:0] folded;
    if (ENABLE_FOLD) begin : enabled
      assign folded = {`ENG.scorer.owner_q[19].live, `ENG.scorer.owner_q[11].live,
                       `ENG.rank_valid, `ENG.live, `ENG.issue, `ENG.select_merge,
                       `ENG.input_wait, `ENG.group_start, `ENG.group_done, `ENG.busy_o};
      assign low_o[c] = `ENG.scorer.low_dot;
      assign high_o[c] = `ENG.scorer.high_dot;
      assign rank_o[c] = `ENG.rank;
    end else begin : native
      assign folded = '0;
      assign low_o[c] = '0;
      assign high_o[c] = '0;
      assign rank_o[c] = '0;
    end
    for (genvar b = 0; b < 32; ++b)
      assign list_o[c][32*b+:32] = `ASY.u_smem_fabric.u_smem.bank[b].mem[{5'd28,list_line_i}];
    assign pc_o[c] = `CPU.pc[31:0];
    assign copy_addr_o[c] = `ASY.tma_issue_req.global_addr[31:0];
    assign copy_o[c] = {`ASY.tma_issue_req_valid && `ASY.tma_issue_req_ready,
                         `ASY.tma_issue_req.smem_row, `ASY.tma_issue_req.tile_lines};
    for (genvar l = 0; l < 8; ++l) begin : lanes
      assign load_o[c][l] = `CPU.lsu_gmem_req_valid && `CPU.lsu_gmem_req_ready &&
                            !`CPU.lsu_gmem_req.is_write && `CPU.lsu_gmem_req.lane_mask[l] &&
                            `CPU.lsu_gmem_req.size[l] == 2'd3;
      assign load_addr_o[c][32*l+:32] = `CPU.lsu_gmem_req.addr[l][31:0];
    end
    // Partition core clocks. The first matching condition owns the sample.
    // The separate event flags may overlap across warps.
    logic [3:0] state;
    always_comb begin
      if (`CPU.issue) state = 0;
      else if (`CPU.exec_q) begin
        if (`CPU.fp_denied) state = 1;
        else if (`CPU.hazard) state = 2;
        else if (`CPU.wb_stall) state = 3;
        else state = 4;
      end else if (`CPU.available) state = 5;
      else if (`CPU.closing_q || `CPU.idle_o) state = 6;
      else if (|(`CPU.active_q & `CPU.warp_waiting_i)) state = 7;
      else if (|(`CPU.active_q & `CPU.pending_q)) state = 8;
      else if (|(`CPU.active_q & `CPU.smem_blocked)) state = 9;
      else if (|(`CPU.active_q & `CPU.gmem_blocked)) state = 10;
      else state = 11;
    end
    assign native_o[c] = `DOT.f_data;
    assign dot_o[c] = {1'b0, `DOT.f_rsp[0], `DOT.f_tag_q[4].j, `DOT.f_tag_q[4].u, folded};
    assign events_o[c] = {
      `CL.fold_wr_retire[c], `CL.fold_wr_valid[c] && !`CL.fold_wr_ready[c],
      `CL.idx_rd_req_valid[c] && !`CL.idx_rd_req_ready[c],
      `CL.tma_rd_req_valid[c] && !`CL.tma_rd_req_ready[c],
      `CL.l1d_rd_req_valid[c] && !`CL.l1d_rd_req_ready[c],
      `CL.l1d_wr_req_valid[c] && !`CL.l1d_wr_req_ready[c],
      `ASY.mma_cmd_valid && `ASY.mma_cmd_ready, `ASY.idx_start_valid,
      `CPU.exec_q && `CPU.fp_denied, `CPU.exec_q && `CPU.wb_stall,
      `CPU.exec_q && `CPU.hazard, `CPU.exec_q, |`CPU.pending_q,
      |`CPU.gmem_blocked, |`CPU.smem_blocked, |`CPU.warp_waiting_i,
      `ASY.mma_any_live, `ASY.win_active.busy, !`ASY.tma_drained,
      `ASY.fp4_beat, `ASY.wide_beat, `CPU.fp_start, `CPU.issue, `CPU.wid, 2'd0, state
    };
    `undef ENG
    `undef DOT
    `undef ASY
    `undef CPU
    `undef CORE
  end
  `undef L2
  `undef CL
endmodule
