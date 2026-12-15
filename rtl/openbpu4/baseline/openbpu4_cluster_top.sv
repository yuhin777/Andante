// OpenBPU4SimConfig and OpenBPU4FPGAConfig share this hierarchy. A single
// core is also supported to exercise the same cluster boundary in bring-up.
module openbpu4_cluster_top import openbpu4_pkg::*; #(
  parameter int unsigned NUM_CORES = 4,
  parameter int unsigned DOT_P = 4,
  parameter int unsigned L2_BYTES = 262144,
  parameter bit ATTENTION_ONLY = 1'b0,
  parameter bit ENABLE_K32 = 1'b0,
  parameter bit ENABLE_DIRECT = 1'b0,
  parameter bit ENABLE_VEC = 1'b0,
  parameter bit ENABLE_FOLD = 1'b0,
  parameter bit ENABLE_IDX = 1'b0,
  localparam int unsigned CoreW = NUM_CORES > 1 ? $clog2(NUM_CORES) : 1
) (
  input logic clk, rst_n,
  input logic launch_clear_i, core_run_en_i, preload_drained_i, preload_err_valid_i,
  input logic [63:0] preload_err_addr_i, code_buffer_i, data_buffer_i, ddr_bytes_i,
  input logic [31:0] expected_ctas_per_core_i,
  input logic [10:0] scan_rows_i,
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
  output logic [31:0] l2_tma_hit_cnt_o,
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
  input logic [1:0] m_axi_bresp
);
  typedef logic [NUM_CORES-1:0] Cores;
  Cores lock_req, lock_ready, flush_done, lock_release, global_store, grant, picked;
  logic paused, flush, core_rst_n, abort_run, kill_now, abort_reset_seen_q;
  Cores core_idle, saved_idle_q;
  Cores idx_rd_req_valid, idx_rd_req_ready, idx_rd_rsp_valid, idx_rd_rsp_ready;
  idx_l2_rd_req_t [NUM_CORES-1:0] idx_rd_req;
  idx_l2_rd_rsp_t [NUM_CORES-1:0] idx_rd_rsp;
  Cores idx_error, perf_release;
  Cores fold_wr_valid, fold_wr_ready, fold_wr_retire, fold_complete;
  l1d_l2_wr_req_t [NUM_CORES-1:0] fold_wr_req;
  logic [10:0] scan_rows_q;
  if (ENABLE_FOLD) begin : gen_scan_rows
    always_ff @(posedge clk) begin
      if (!rst_n) scan_rows_q <= '0;
      else if (launch_clear_i) scan_rows_q <= scan_rows_i;
    end
  end else begin : gen_no_scan_rows
    assign scan_rows_q = '0;
  end
  idx_fault_info_t [NUM_CORES-1:0] idx_detail;
  idx_perf_t [NUM_CORES-1:0] idx_perf;
  logic [NUM_CORES-1:0][4:0] engines_idle, saved_engines_q;
  assign cores_idle_o = cluster_done_o ? saved_idle_q : core_idle;
  assign engines_idle_o = cluster_done_o ? saved_engines_q : engines_idle;
  Cores fault_now;
  logic [NUM_CORES-1:0][3:0] errors;
  logic [NUM_CORES-1:0][63:0] bad_addr;
  logic [NUM_CORES-1:0] tma_rd_req_valid;
  logic [NUM_CORES-1:0] tma_rd_req_ready;
  tma_l2_rd_req_t [NUM_CORES-1:0] tma_rd_req;
  logic [NUM_CORES-1:0] tma_rd_rsp_valid;
  logic [NUM_CORES-1:0] tma_rd_rsp_ready;
  tma_l2_rd_rsp_t [NUM_CORES-1:0] tma_rd_rsp;
  logic [NUM_CORES-1:0] l1d_rd_req_valid;
  logic [NUM_CORES-1:0] l1d_rd_req_ready;
  l1d_l2_rd_req_t [NUM_CORES-1:0] l1d_rd_req;
  logic [NUM_CORES-1:0] l1d_rd_rsp_valid;
  logic [NUM_CORES-1:0] l1d_rd_rsp_ready;
  l1d_l2_rd_rsp_t [NUM_CORES-1:0] l1d_rd_rsp;
  logic [NUM_CORES-1:0] l1d_wr_req_valid;
  logic [NUM_CORES-1:0] l1d_wr_req_ready;
  l1d_l2_wr_req_t [NUM_CORES-1:0] l1d_wr_req;
  logic [NUM_CORES-1:0] l2_core_wr_drained_o;
  logic l2_axi_err_valid_o;
  logic l2_axi_err_is_wr_o;
  logic [63:0] l2_axi_err_addr_o;

  for (genvar c = 0; c < NUM_CORES; ++c) begin : gen_core
    if (ENABLE_IDX) begin : gen_snapshot
      always_ff @(posedge clk) begin
        if (!rst_n || launch_clear_i) idx_snapshot_o[c] <= '0;
        else if (core_rst_n && perf_release[c]) idx_snapshot_o[c] <= idx_perf[c][2182:7];
      end
    end else begin : gen_no_snapshot
      assign idx_snapshot_o[c] = '0;
    end
    openbpu4_core_top #(.ATTENTION_ONLY(ATTENTION_ONLY), .ENABLE_K32(ENABLE_K32), .ENABLE_DIRECT(ENABLE_DIRECT), .ENABLE_VEC(ENABLE_VEC), .HART_ID(c), .NUM_CORES(NUM_CORES), .DOT_P(DOT_P),
                         .ENABLE_IDX(ENABLE_IDX), .ENABLE_FOLD(ENABLE_FOLD)) core (
      .scan_rows_i(scan_rows_q), .fold_complete_o(fold_complete[c]),
      .fold_wr_valid(fold_wr_valid[c]), .fold_wr_ready(fold_wr_ready[c]),
      .fold_wr_req(fold_wr_req[c]), .fold_wr_retire(fold_wr_retire[c]),
      .platform_rst_n(rst_n), .launch_clear_i, .abort_i(abort_run),
      .idx_rd_req_valid(idx_rd_req_valid[c]), .idx_rd_req_ready(idx_rd_req_ready[c]),
      .idx_rd_req(idx_rd_req[c]), .idx_rd_rsp_valid(idx_rd_rsp_valid[c]),
      .idx_rd_rsp_ready(idx_rd_rsp_ready[c]), .idx_rd_rsp(idx_rd_rsp[c]),
      .idx_err_valid_o(idx_error[c]), .idx_fault_info_o(idx_detail[c]),
      .idx_perf_o(idx_perf[c]), .idx_totals_o(idx_totals_o[c]), .perf_release_o(perf_release[c]),
      .clk,
      .rst_n(core_rst_n),
      .counter_reset_i(!rst_n || launch_clear_i),
      .ddr_bytes_i,
      .iram_preload_we_i(iram_preload_we_i && !core_run_en_i),
      .iram_preload_addr_i,
      .iram_preload_wdata_i,
      .idle_o(core_idle[c]),
      .engines_idle_o(engines_idle[c]),
      .fault_now_o(fault_now[c]),
      .error_o(errors[c]),
      .bad_addr_o(bad_addr[c]),
      .perf_counters_o(perf_counters_o[c]),
      .per_cta_snapshot_o(per_cta_snapshot_o[c]),
      .pause_i(paused),
      .flush_i(flush),
      .grant_i(grant[c]),
      .foreign_store_i(|(global_store & ~(Cores'(1) << c)) ||
                       (ENABLE_FOLD && |(fold_wr_valid & fold_wr_ready))),
      .lock_req_o(lock_req[c]),
      .lock_ready_o(lock_ready[c]),
      .flush_done_o(flush_done[c]),
      .release_o(lock_release[c]),
      .global_store_o(global_store[c]),
      .tma_l2_rd_req_valid(tma_rd_req_valid[c]),
      .tma_l2_rd_req_ready(tma_rd_req_ready[c]),
      .tma_l2_rd_req(tma_rd_req[c]),
      .tma_l2_rd_rsp_valid(tma_rd_rsp_valid[c]),
      .tma_l2_rd_rsp_ready(tma_rd_rsp_ready[c]),
      .tma_l2_rd_rsp(tma_rd_rsp[c]),
      .l2_rd_req_valid(l1d_rd_req_valid[c]),
      .l2_rd_req_ready(l1d_rd_req_ready[c]),
      .l2_rd_req(l1d_rd_req[c]),
      .l2_rd_rsp_valid(l1d_rd_rsp_valid[c]),
      .l2_rd_rsp_ready(l1d_rd_rsp_ready[c]),
      .l2_rd_rsp(l1d_rd_rsp[c]),
      .l2_wr_req_valid(l1d_wr_req_valid[c]),
      .l2_wr_req_ready(l1d_wr_req_ready[c]),
      .l2_wr_req(l1d_wr_req[c]),
      .l2_core_wr_drained_i(l2_core_wr_drained_o[c]),
      .l1d_drained_o(l1d_drained_o[c])
    );
  end

  openbpu4_l2_cache #(
    .NUM_CORES(NUM_CORES), .L2_BYTES(L2_BYTES), .ENABLE_IDX(ENABLE_IDX || ENABLE_FOLD), .ENABLE_FOLD(ENABLE_FOLD)
  ) u_l2_cache (
    .fold_wr_valid, .fold_wr_ready, .fold_wr_req, .fold_wr_retire,
    .idx_rd_req_valid, .idx_rd_req_ready, .idx_rd_req,
    .idx_rd_rsp_valid, .idx_rd_rsp_ready, .idx_rd_rsp, .l2_idx_perf_o,
    .clk,
    .rst_n,
    .launch_clear_i,
    .abort_i(abort_run),
    .data_buffer_i,
    .tma_rd_req_valid,
    .tma_rd_req_ready,
    .tma_rd_req,
    .tma_rd_rsp_valid,
    .tma_rd_rsp_ready,
    .tma_rd_rsp,
    .l1d_rd_req_valid,
    .l1d_rd_req_ready,
    .l1d_rd_req,
    .l1d_rd_rsp_valid,
    .l1d_rd_rsp_ready,
    .l1d_rd_rsp,
    .l1d_wr_req_valid,
    .l1d_wr_req_ready,
    .l1d_wr_req,
    .l2_core_wr_drained_o,
    .l2_drained_o,
    .l2_hit_cnt_o,
    .l2_miss_cnt_o,
    .l2_tma_hit_cnt_o,
    .l2_l1d_hit_cnt_o,
    .l2_axi_err_valid_o,
    .l2_axi_err_is_wr_o,
    .l2_axi_err_addr_o,
    .m_axi_arvalid,
    .m_axi_arready,
    .m_axi_arid,
    .m_axi_araddr,
    .m_axi_arlen,
    .m_axi_arsize,
    .m_axi_arburst,
    .m_axi_rvalid,
    .m_axi_rready,
    .m_axi_rid,
    .m_axi_rdata,
    .m_axi_rresp,
    .m_axi_rlast,
    .m_axi_awvalid,
    .m_axi_awready,
    .m_axi_awid,
    .m_axi_awaddr,
    .m_axi_awlen,
    .m_axi_awsize,
    .m_axi_awburst,
    .m_axi_wvalid,
    .m_axi_wready,
    .m_axi_wdata,
    .m_axi_wstrb,
    .m_axi_wlast,
    .m_axi_bvalid,
    .m_axi_bready,
    .m_axi_bid,
    .m_axi_bresp
  );

  // All cores first drain their ordinary LSU ports. A common invalidation
  // prevents an old L1D hit bypassing a previous core's atomic store.
  typedef enum logic [1:0] {Run, Invalidate, Exclusive} lock_state_t;
  lock_state_t lock_q;
  Cores owner_q;
  assign paused = !ATTENTION_ONLY && (|lock_req || lock_q != Run);
  assign flush = !ATTENTION_ONLY && lock_q == Run && (|lock_req) && (&lock_ready);
  assign grant = !ATTENTION_ONLY && lock_q == Exclusive ? owner_q : '0;
  assign picked = lock_req & (~lock_req + Cores'(1));
  always_ff @(posedge clk) begin
    if (!core_rst_n) begin
      lock_q <= Run;
      owner_q <= '0;
    end else begin
      case (lock_q)
        Run: if (flush) begin
          owner_q <= picked;
          lock_q <= Invalidate;
        end
        Invalidate: if (&flush_done) lock_q <= Exclusive;
        default: if (|lock_release) lock_q <= Run;
      endcase
    end
  end

  logic started_q, drained, normal, target_met, running, deadline;
  logic [3:0] fault;
  logic [CoreW-1:0] fault_core;
  logic [63:0] fault_addr;
  always_comb begin
    target_met = 1'b1;
    for (int c = 0; c < NUM_CORES; ++c)
      if (expected_ctas_per_core_i != 0 &&
          perf_counters_o[c].cta_releases != expected_ctas_per_core_i) target_met = 1'b0;
  end
  assign running = core_run_en_i && !cluster_done_o && first_err_o == 0;
  assign drained = preload_drained_i && (&l1d_drained_o) && l2_drained_o;
  // A short program is a failed request, even with the timeout disabled.
  logic at_exit, missing;
  assign at_exit = started_q && (&cores_idle_o) && drained;
  assign missing = ENABLE_FOLD && at_exit && !(&fold_complete);
  assign normal = at_exit && target_met && !missing;
  assign deadline = timeout_cycles_i != 0 && elapsed_cycles_o + 64'd1 >= timeout_cycles_i;
  // Report one error per launch. Errors on the deadline take precedence over
  // success. A timeout only applies to a run that did not finish on that edge.
  always_comb begin
    fault = 0;
    fault_core = 0;
    fault_addr = 0;
    if (running) begin
      if (deadline && !normal) fault = 7;
      if (l2_axi_err_valid_o) begin
        fault = l2_axi_err_is_wr_o ? 4'd6 : 4'd5;
        fault_addr = l2_axi_err_addr_o;
      end
      for (int c = NUM_CORES - 1; c >= 0; --c) begin
        // Lowest hart wins. A SIMT fault on that hart takes priority.
        if (missing && !fold_complete[c]) begin
          fault = 4'd9;
          fault_core = CoreW'(c);
          fault_addr = SmemBase + 64'hff80;
        end
        if (idx_error[c]) begin
          fault = 4'd8;
          fault_core = CoreW'(c);
          fault_addr = SmemBase + 64'hff80;
        end
        if (errors[c] != 0) begin
          fault = errors[c];
          fault_core = CoreW'(c);
          fault_addr = bad_addr[c];
        end
      end
    end
    if (preload_err_valid_i) begin
      fault = 5;
      fault_core = 0;
      fault_addr = preload_err_addr_i;
    end
  end
  // Stop externally visible effects on the detecting edge. Only the
  // registered failure drives the distributed synchronous core resets.
  // Fault classification and hart/address priority are off both paths.
  assign kill_now = preload_err_valid_i ||
                    (running && (missing || (deadline && !normal) || l2_axi_err_valid_o ||
                                 (|idx_error) || (|fault_now)));
  assign abort_run = !launch_clear_i && (kill_now || first_err_o != 0);
  assign core_rst_n = rst_n && core_run_en_i && !launch_clear_i && first_err_o == 0;

  always_ff @(posedge clk) begin
    if (!rst_n || launch_clear_i) begin
      cluster_done_o <= 1'b0;
      first_err_o <= '0;
      err_addr_o <= '0;
      idx_fault_info_o <= '0;
      err_core_id_o <= '0;
      elapsed_cycles_o <= '0;
      started_q <= 1'b0;
      abort_reset_seen_q <= 1'b0;
      saved_idle_q <= '0;
      saved_engines_q <= '0;
    end else if (!cluster_done_o) begin
      saved_idle_q <= core_idle;
      saved_engines_q <= engines_idle;
      if (running) started_q <= 1'b1;
      if (running || started_q) elapsed_cycles_o <= elapsed_cycles_o + 1'b1;
      if (first_err_o != 0) begin
        // Sample drain and idle only after a full edge of local reset.
        abort_reset_seen_q <= 1'b1;
        if (abort_reset_seen_q && drained) cluster_done_o <= 1'b1;
      end else if (fault != 0) begin
        first_err_o <= fault;
        err_addr_o <= fault_addr;
        if (fault == 4'd8) idx_fault_info_o <= idx_detail[fault_core];
        err_core_id_o <= fault_core;
      end else if (normal) cluster_done_o <= 1'b1;
    end
  end
`ifndef SYNTHESIS
  initial begin
    assert (!(ENABLE_IDX && ENABLE_FOLD));
    assert (NUM_CORES inside {1, 2, 4});
    assert (DOT_P == 2 || DOT_P == 4);
  end
  always_ff @(posedge clk) if (rst_n) begin
    assert (kill_now == (fault != 0));
    if (abort_run) assert (!(|perf_release));
    if (first_err_o != 0) assert (!core_rst_n);
    if (cluster_done_o && first_err_o != 0) assert (abort_reset_seen_q);
    if (launch_clear_i) assert (drained && !abort_run && !core_run_en_i);
    if (abort_run || !core_run_en_i) begin
      assert (!(|(fold_wr_valid & fold_wr_ready)));
      assert (!(|(idx_rd_req_valid & idx_rd_req_ready)));
      assert (!(|(tma_rd_req_valid & tma_rd_req_ready)));
      assert (!(|(l1d_rd_req_valid & l1d_rd_req_ready)));
      assert (!(|(l1d_wr_req_valid & l1d_wr_req_ready)));
    end
    if (cluster_done_o && !launch_clear_i) assert (drained);
    assert ($onehot0(grant));
  end
  assert property (@(posedge clk) disable iff (!rst_n || launch_clear_i)
    first_err_o != 0 |=> $stable({first_err_o, err_core_id_o, err_addr_o, idx_fault_info_o}));
`endif
endmodule
