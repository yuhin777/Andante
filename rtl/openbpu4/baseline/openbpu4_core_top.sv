module openbpu4_core_top import openbpu4_pkg::*; #(
  parameter int unsigned HART_ID = 0,
  parameter int unsigned NUM_CORES = 2,
  parameter int unsigned DOT_P = 4,
  parameter bit ATTENTION_ONLY = 1'b0,
  parameter bit ENABLE_K32 = 1'b0,
  parameter bit ENABLE_DIRECT = 1'b0,
  parameter bit ENABLE_VEC = 1'b0,
  parameter bit ENABLE_FOLD = 1'b0,
  parameter bit ENABLE_IDX = 1'b0
) (
  input logic clk, rst_n,
  input logic platform_rst_n, launch_clear_i, abort_i,
  input logic [10:0] scan_rows_i,
  output logic fold_complete_o,
  output logic fold_wr_valid,
  input logic fold_wr_ready, fold_wr_retire,
  output l1d_l2_wr_req_t fold_wr_req,
  output logic idx_rd_req_valid,
  input logic idx_rd_req_ready,
  output idx_l2_rd_req_t idx_rd_req,
  input logic idx_rd_rsp_valid,
  output logic idx_rd_rsp_ready,
  input idx_l2_rd_rsp_t idx_rd_rsp,
  output logic idx_err_valid_o,
  output idx_fault_info_t idx_fault_info_o,
  output idx_perf_t idx_perf_o,
  output idx_totals_t idx_totals_o,
  output logic perf_release_o,
  input logic counter_reset_i,
  input logic [63:0] ddr_bytes_i,
  input logic iram_preload_we_i,
  input logic [11:0] iram_preload_addr_i,
  input logic [63:0] iram_preload_wdata_i,
  output logic idle_o,
  output logic [4:0] engines_idle_o,
  output logic fault_now_o,
  output logic [3:0] error_o,
  output logic [63:0] bad_addr_o,
  output core_perf_t perf_counters_o, per_cta_snapshot_o,
  input logic pause_i, flush_i, grant_i, foreign_store_i,
  output logic lock_req_o, lock_ready_o, flush_done_o, release_o, global_store_o,
  output logic tma_l2_rd_req_valid,
  input logic tma_l2_rd_req_ready,
  output tma_l2_rd_req_t tma_l2_rd_req,
  input logic tma_l2_rd_rsp_valid,
  output logic tma_l2_rd_rsp_ready,
  input tma_l2_rd_rsp_t tma_l2_rd_rsp,
  output logic l2_rd_req_valid,
  input logic l2_rd_req_ready,
  output l1d_l2_rd_req_t l2_rd_req,
  input logic l2_rd_rsp_valid,
  output logic l2_rd_rsp_ready,
  input l1d_l2_rd_rsp_t l2_rd_rsp,
  output logic l2_wr_req_valid,
  input logic l2_wr_req_ready,
  output l1d_l2_wr_req_t l2_wr_req,
  input logic l2_core_wr_drained_i,
  output logic l1d_drained_o
);
  logic [7:0] req_valid;
  logic [7:0] req_ready;
  custom2_req_t [7:0] req;
  logic [7:0] rsp_valid;
  logic [7:0] rsp_ready;
  custom2_sync_rsp_t [7:0] rsp;
  logic [7:0] warp_waiting;
  logic [7:0] warp_woke, vec_owners;
  logic vec_publish;
  logic [2:0] vec_wid;
  logic [4:0] vec_flags;
  logic lsu_smem_store_inflight;
  logic lsu_gmem_store_inflight;
  logic cta_active;
  logic cta_close_req;
  logic cta_close_ack;
  logic simt_lsu_smem_req_valid;
  logic simt_lsu_smem_req_ready;
  lsu_smem_req_t simt_lsu_smem_req;
  logic simt_lsu_smem_rsp_valid;
  logic simt_lsu_smem_rsp_ready;
  lsu_smem_rsp_t simt_lsu_smem_rsp;
  logic win_freg_wr_valid;
  logic win_freg_wr_ready;
  win_freg_wr_t win_freg_wr;
  logic win_freg_rd_req_valid;
  win_freg_rd_req_t win_freg_rd_req;
  logic [255:0] win_freg_rd_rsp_data;
  logic async_ireg_wr_valid;
  logic async_ireg_wr_ready;
  async_ireg_wr_t async_ireg_wr;
  logic [7:0][15:0] win_freg_busy;
  logic [7:0][31:1] win_ireg_busy;
  logic simt_lsu_gmem_req_valid;
  logic simt_lsu_gmem_req_ready;
  lsu_gmem_req_t simt_lsu_gmem_req;
  logic simt_lsu_gmem_rsp_valid;
  logic simt_lsu_gmem_rsp_ready;
  lsu_gmem_rsp_t simt_lsu_gmem_rsp;
  logic [12:0] fetch;
  logic [31:0] instr;
  logic simt_idle;
  logic fence_issue, fence_pending_q, local_fence_start;
  typedef enum logic [1:0] {NoFence, RouterFence, LocalFence, ClusterFlush} fence_owner_t;
  fence_owner_t fence_owner_q;
  logic amo_issue;
  logic amo_global;
  logic [2:0] amo_wid;
  logic [4:0] amo_fn;
  lsu_gmem_req_t amo_op;
  logic amo_done;
  logic [7:0][63:0] amo_result;
  logic simt_lsu_idle;
  logic l1d_fence_req_valid;
  logic l1d_fence_req_ready;
  logic l1d_fence_done;
  logic lsu_smem_req_valid;
  logic lsu_smem_req_ready;
  lsu_smem_req_t lsu_smem_req;
  logic lsu_smem_rsp_valid;
  logic lsu_smem_rsp_ready;
  lsu_smem_rsp_t lsu_smem_rsp;
  logic async_idle, exit_idle;
  logic memory_idle;
  logic tma_store, idx_store;
  assign perf_release_o = cta_close_ack && !abort_i;

  // The launch aperture is static before the first instruction fetch.
  // Keep two local consumers per hart instead of distributing bytes_q
  // directly to every LSU lane and descriptor comparator in the cluster.
  (* keep = "true" *) logic [63:0] simt_bytes_q, async_bytes_q;
  always_ff @(posedge clk) begin
    simt_bytes_q <= ddr_bytes_i;
    async_bytes_q <= ddr_bytes_i;
  end
  core_perf_t events;
  logic lsu_gmem_req_valid;
  logic lsu_gmem_req_ready;
  lsu_gmem_req_t lsu_gmem_req;
  logic lsu_gmem_rsp_valid;
  logic lsu_gmem_rsp_ready;
  lsu_gmem_rsp_t lsu_gmem_rsp;
  logic cache_fence_req_valid;
  logic cache_fence_req_ready;
  logic cache_fence_done;

  openbpu4_iram u_iram (
    .clk, .we_i(iram_preload_we_i), .addr_i(iram_preload_addr_i),
    .wdata_i(iram_preload_wdata_i), .fetch_i(fetch), .instr_o(instr)
  );

  openbpu4_simt_core #(.ATTENTION_ONLY(ATTENTION_ONLY), .ENABLE_VEC(ENABLE_VEC),
    .HART_ID(HART_ID), .ENABLE_IDX(ENABLE_IDX), .ENABLE_FOLD(ENABLE_FOLD), .SHARE_PES(DOT_P == 2)
  ) u_simt_core (
    .clk,
    .rst_n,
    .cancel_i(abort_i),
    .ddr_bytes_i(simt_bytes_q),
    .req_valid,
    .req_ready,
    .req,
    .rsp_valid,
    .rsp_ready,
    .rsp,
    .warp_waiting_i(warp_waiting),
    .warp_woke_i(warp_woke), .vec_owners, .vec_publish, .vec_wid, .vec_flags,
    .lsu_smem_store_inflight_o(lsu_smem_store_inflight),
    .lsu_gmem_store_inflight_o(lsu_gmem_store_inflight),
    .cta_active_o(cta_active),
    .cta_close_req_o(cta_close_req),
    .cta_close_ack_i(cta_close_ack),
    .lsu_smem_req_valid(simt_lsu_smem_req_valid),
    .lsu_smem_req_ready(simt_lsu_smem_req_ready),
    .lsu_smem_req(simt_lsu_smem_req),
    .lsu_smem_rsp_valid(simt_lsu_smem_rsp_valid),
    .lsu_smem_rsp_ready(simt_lsu_smem_rsp_ready),
    .lsu_smem_rsp(simt_lsu_smem_rsp),
    .win_freg_wr_valid,
    .win_freg_wr_ready,
    .win_freg_wr,
    .win_freg_rd_req_valid,
    .win_freg_rd_req,
    .win_freg_rd_rsp_data,
    .async_ireg_wr_valid,
    .async_ireg_wr_ready,
    .async_ireg_wr,
    .win_freg_busy_i(win_freg_busy),
    .win_ireg_busy_i(win_ireg_busy),
    .lsu_gmem_req_valid(simt_lsu_gmem_req_valid),
    .lsu_gmem_req_ready(simt_lsu_gmem_req_ready),
    .lsu_gmem_req(simt_lsu_gmem_req),
    .lsu_gmem_rsp_valid(simt_lsu_gmem_rsp_valid),
    .lsu_gmem_rsp_ready(simt_lsu_gmem_rsp_ready),
    .lsu_gmem_rsp(simt_lsu_gmem_rsp),
    .fetch_o(fetch),
    .instr_i(instr),
    .idle_o(simt_idle),
    .fault_now_o,
    .error_o,
    .bad_addr_o,
    .pause_i(pause_i || fence_pending_q),
    .fence_issue_o(fence_issue),
    .amo_issue_o(amo_issue),
    .amo_global_o(amo_global),
    .amo_wid_o(amo_wid),
    .amo_fn_o(amo_fn),
    .amo_op_o(amo_op),
    .amo_done_i(amo_done),
    .amo_result_i(amo_result),
    .lsu_idle_o(simt_lsu_idle)
  );

  openbpu4_async_subsystem_top #(.ENABLE_K32(ENABLE_K32), .ENABLE_DIRECT(ENABLE_DIRECT), .ENABLE_VEC(ENABLE_VEC),
    .COMPACT_STATUS(ATTENTION_ONLY),
    .DOT_P(DOT_P), .ENABLE_IDX(ENABLE_IDX), .ENABLE_FOLD(ENABLE_FOLD),
    .NUM_CORES(NUM_CORES), .HART_ID(HART_ID)
  ) u_async_subsystem_top (
    .scan_rows_i, .fold_complete_o, .fold_wr_valid, .fold_wr_ready, .fold_wr_req, .fold_wr_retire,
    .platform_rst_n, .launch_clear_i, .abort_i, .cta_active_i(cta_active),
    .idx_rd_req_valid, .idx_rd_req_ready, .idx_rd_req,
    .idx_rd_rsp_valid, .idx_rd_rsp_ready, .idx_rd_rsp, .idx_store_o(idx_store),
    .idx_err_valid_o, .idx_fault_info_o, .idx_perf_o, .idx_totals_o,
    .clk,
    .rst_n,
    .ddr_bytes_i(async_bytes_q),
    .req_valid,
    .req_ready,
    .req,
    .rsp_valid,
    .rsp_ready,
    .rsp,
    .warp_waiting_o(warp_waiting),
    .warp_woke_o(warp_woke), .vec_owners, .vec_publish, .vec_wid, .vec_flags,
    .lsu_smem_store_inflight_i(lsu_smem_store_inflight),
    .lsu_gmem_store_inflight_i(lsu_gmem_store_inflight),
    .cta_close_req_i(cta_close_req),
    .cta_close_ack_o(cta_close_ack),
    .l1d_fence_req_valid,
    .l1d_fence_req_ready,
    .l1d_fence_done_i(l1d_fence_done),
    .tma_l2_rd_req_valid,
    .tma_l2_rd_req_ready,
    .tma_l2_rd_req,
    .tma_l2_rd_rsp_valid,
    .tma_l2_rd_rsp_ready,
    .tma_l2_rd_rsp,
    .lsu_smem_req_valid,
    .lsu_smem_req_ready,
    .lsu_smem_req,
    .lsu_smem_rsp_valid,
    .lsu_smem_rsp_ready,
    .lsu_smem_rsp,
    .win_freg_wr_valid,
    .win_freg_wr_ready,
    .win_freg_wr,
    .win_freg_rd_req_valid,
    .win_freg_rd_req,
    .win_freg_rd_rsp_data,
    .async_ireg_wr_valid,
    .async_ireg_wr_ready,
    .async_ireg_wr,
    .win_freg_busy_o(win_freg_busy),
    .win_ireg_busy_o(win_ireg_busy),
    .async_idle_o(async_idle), .exit_idle_o(exit_idle),
    .engines_idle_o(engines_idle_o[4:1]),
    .memory_idle_o(memory_idle),
    .tma_store_o(tma_store),
    .events_o(events)
  );

  openbpu4_l1d_cache u_l1d_cache (
    .clk,
    .rst_n,
    .lsu_gmem_req_valid,
    .lsu_gmem_req_ready,
    .lsu_gmem_req,
    .lsu_gmem_rsp_valid,
    .lsu_gmem_rsp_ready,
    .lsu_gmem_rsp,
    .l2_rd_req_valid,
    .l2_rd_req_ready,
    .l2_rd_req,
    .l2_rd_rsp_valid,
    .l2_rd_rsp_ready,
    .l2_rd_rsp,
    .l2_wr_req_valid,
    .l2_wr_req_ready,
    .l2_wr_req,
    .l2_core_wr_drained_i,
    .fence_req_valid(cache_fence_req_valid),
    .fence_req_ready(cache_fence_req_ready),
    .fence_done_o(cache_fence_done),
    .l1d_drained_o
  );

  assign engines_idle_o[0] = simt_idle && simt_lsu_idle && !lock_req_o;
  assign idle_o = engines_idle_o[0] && exit_idle;
`ifndef SYNTHESIS
  // The Router consumes only accepted SIMT offers. A warp cannot become
  // idle before its reply and any required wake and writeback have arrived.
  always_ff @(posedge clk) if (rst_n) begin
    assert ((u_async_subsystem_top.u_cmd_router.pending_q & ~u_simt_core.pending_q) == 0);
    assert (idle_o == (engines_idle_o[0] && async_idle));
    if (simt_idle) begin
      assert (u_simt_core.pending_q == '0);
      assert (!u_async_subsystem_top.bar_router_req_valid);
    end
  end
`endif
  // RV64 FENCE pauses only this scheduler. Let older LSU requests reach
  // their fabrics before the cache blocks new traffic and drains through B.
  // A buffered FENCE.GMEM wins a tie. A concurrent AMO waits for this core
  // to finish, so the local drain must keep progressing even under pause_i.
  // A dispatched FENCE.GMEM is already pending in the router. memory_idle
  // covers it and unaccepted offers without waiting for the winning grant.
  assign local_fence_start = fence_pending_q && simt_lsu_idle && memory_idle &&
                             cache_fence_req_ready;
  assign lock_ready_o = simt_lsu_idle && memory_idle && l1d_drained_o && !fence_pending_q;
  assign cache_fence_req_valid = flush_i || l1d_fence_req_valid || local_fence_start;
  assign l1d_fence_req_ready = cache_fence_req_ready;
  assign l1d_fence_done = cache_fence_done && fence_owner_q == RouterFence;
  assign flush_done_o = cache_fence_done && fence_owner_q == ClusterFlush;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      fence_pending_q <= 1'b0;
      fence_owner_q <= NoFence;
    end else begin
      if (fence_issue) fence_pending_q <= 1'b1;
      if (cache_fence_req_valid && cache_fence_req_ready) begin
        if (flush_i) fence_owner_q <= ClusterFlush;
        else if (local_fence_start) fence_owner_q <= LocalFence;
        else fence_owner_q <= RouterFence;
      end else if (cache_fence_done) begin
        fence_owner_q <= NoFence;
        if (fence_owner_q == LocalFence) fence_pending_q <= 1'b0;
      end
    end
  end

  assign global_store_o = lsu_gmem_req_valid && lsu_gmem_req_ready && lsu_gmem_req.is_write;
  logic amo_busy;
  if (ATTENTION_ONLY) begin : gen_plain_lsu
    assign lock_req_o = 1'b0;
    assign release_o = 1'b0;
    assign amo_busy = 1'b0;
    assign amo_done = 1'b0;
    assign amo_result = '0;
    assign lsu_smem_req_valid = simt_lsu_smem_req_valid;
    assign lsu_smem_req = simt_lsu_smem_req;
    assign simt_lsu_smem_req_ready = lsu_smem_req_ready;
    assign simt_lsu_smem_rsp = lsu_smem_rsp;
    assign simt_lsu_smem_rsp_valid = lsu_smem_rsp_valid;
    assign lsu_smem_rsp_ready = simt_lsu_smem_rsp_ready;
    assign lsu_gmem_req_valid = simt_lsu_gmem_req_valid;
    assign lsu_gmem_req = simt_lsu_gmem_req;
    assign simt_lsu_gmem_req_ready = lsu_gmem_req_ready;
    assign simt_lsu_gmem_rsp = lsu_gmem_rsp;
    assign simt_lsu_gmem_rsp_valid = lsu_gmem_rsp_valid;
    assign lsu_gmem_rsp_ready = simt_lsu_gmem_rsp_ready;
  end else begin : gen_atomic
    // The scheduler stops at an atomic instruction. Drain both ordinary ports,
    // invalidate stale private copies, then use the existing lane replay paths.
    logic global_q, started_q, finished_q;
    logic [2:0] wid_q;
    logic [4:0] fn_q;
    lsu_gmem_req_t op_q, atomic_req;
    lsu_smem_req_t atomic_smem;
    logic atomic_valid, atomic_ready, atomic_rsp_ready;
    wire run_amo = grant_i && !started_q;
    wire normal_local_write = simt_lsu_smem_req_valid && simt_lsu_smem_req_ready &&
                              simt_lsu_smem_req.is_write;
    wire normal_global_write = simt_lsu_gmem_req_valid && simt_lsu_gmem_req_ready &&
                               simt_lsu_gmem_req.is_write;
    assign release_o = grant_i && finished_q && l1d_drained_o && memory_idle;
    always_ff @(posedge clk) begin
      if (!rst_n || release_o) begin
        lock_req_o <= 1'b0;
        started_q <= 1'b0;
        finished_q <= 1'b0;
      end else begin
        if (amo_issue) begin
          lock_req_o <= 1'b1;
          global_q <= amo_global;
          wid_q <= amo_wid;
          fn_q <= amo_fn;
          op_q <= amo_op;
        end
        if (run_amo) started_q <= 1'b1;
        if (amo_done) finished_q <= 1'b1;
      end
    end
    // The drain and flush sequence separates a normal store from the next SC.
    // Register invalidations to keep the cache ready path out of the AMO ALU.
    logic invalidate_global_q, invalidate_local_q;
    always_ff @(posedge clk) begin
      invalidate_global_q <= rst_n && (foreign_store_i || normal_global_write);
      invalidate_local_q <= rst_n && (normal_local_write || tma_store || idx_store);
    end
    openbpu4_amo u_amo (
      .clk, .rst_n, .cta_clear(cta_close_ack), .start_i(run_amo), .global_i(global_q),
      .wid_i(wid_q), .funct5_i(fn_q), .op_i(op_q),
      .invalidate_global_i(invalidate_global_q),
      .invalidate_local_i(invalidate_local_q),
      .busy_o(amo_busy), .done_o(amo_done), .result_o(amo_result),
      .req_valid(atomic_valid), .req_ready(atomic_ready), .req(atomic_req),
      .rsp_valid(grant_i && (global_q ? lsu_gmem_rsp_valid : lsu_smem_rsp_valid)),
      .rsp_ready(atomic_rsp_ready), .rsp(global_q ? lsu_gmem_rsp : lsu_smem_rsp)
    );
    assign atomic_smem.is_write = atomic_req.is_write;
    assign atomic_smem.lane_mask = atomic_req.lane_mask;
    assign atomic_smem.size = atomic_req.size;
    assign atomic_smem.wdata = atomic_req.wdata;
    for (genvar i = 0; i < 8; ++i) begin : gen_atomic_offset
      assign atomic_smem.addr[i] = atomic_req.addr[i][15:0];
    end
    assign atomic_ready = grant_i && (global_q ? lsu_gmem_req_ready : lsu_smem_req_ready);
    assign lsu_smem_req_valid = grant_i ? (!global_q && atomic_valid) : simt_lsu_smem_req_valid;
    assign lsu_smem_req = grant_i ? atomic_smem : simt_lsu_smem_req;
    assign simt_lsu_smem_req_ready = !grant_i && lsu_smem_req_ready;
    assign simt_lsu_smem_rsp = lsu_smem_rsp;
    assign simt_lsu_smem_rsp_valid = !grant_i && lsu_smem_rsp_valid;
    assign lsu_smem_rsp_ready = grant_i ? atomic_rsp_ready : simt_lsu_smem_rsp_ready;
    assign lsu_gmem_req_valid = grant_i ? (global_q && atomic_valid) : simt_lsu_gmem_req_valid;
    assign lsu_gmem_req = grant_i ? atomic_req : simt_lsu_gmem_req;
    assign simt_lsu_gmem_req_ready = !grant_i && lsu_gmem_req_ready;
    assign simt_lsu_gmem_rsp = lsu_gmem_rsp;
    assign simt_lsu_gmem_rsp_valid = !grant_i && lsu_gmem_rsp_valid;
    assign lsu_gmem_rsp_ready = grant_i ? atomic_rsp_ready : simt_lsu_gmem_rsp_ready;
  end

  openbpu4_counters u_counters (
    .clk, .clear_i(counter_reset_i), .enable_i(rst_n && !abort_i), .cta_active_i(cta_active),
    .events_i(events),
    .store_i(global_store_o), .totals_o(perf_counters_o), .snapshot_o(per_cta_snapshot_o)
  );
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n) begin
    if (amo_busy) assert (grant_i);
    if (l1d_fence_req_valid) assert (!memory_idle);
    assert ($onehot0({flush_i, l1d_fence_req_valid, local_fence_start}));
    if (flush_i) assert (cache_fence_req_ready);
    if (cache_fence_done) assert (fence_owner_q != NoFence);
    if (grant_i) assert (simt_lsu_idle && pause_i);
  end
`endif
endmodule
